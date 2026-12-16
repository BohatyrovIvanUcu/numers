use std::ops;

use crate::kernels::sort::rows;
use crate::kernels::typed::{Array, AsView, View};
use crate::kernels::walk::{self, broadcast_shape, broadcast_strides, walk};
use crate::{Bits, Cast, Element, Error, Float, Integer, Number, Result};

fn zip<T: Copy, U>(a: View<T>, b: View<T>, f: impl Fn(T, T) -> U + Sync) -> Result<Array<U>> {
    let (shape, ndim) = broadcast_shape(a.shape(), b.shape())?;
    let shape = &shape[..ndim];
    let sa = broadcast_strides(a.shape(), a.layout.strides(), shape)?;
    let sb = broadcast_strides(b.shape(), b.layout.strides(), shape)?;
    // SAFETY: the inputs are valid views and broadcast to `shape`, the output is fresh memory.
    Ok(unsafe {
        Array::build(shape, |out, s| {
            walk::binary(
                shape,
                (a.ptr, &sa[..ndim]),
                (b.ptr, &sb[..ndim]),
                (out, s),
                f,
            )
        })
    })
}

fn zip3<A: Copy, T: Copy>(
    a: View<A>,
    b: View<T>,
    c: View<T>,
    f: impl Fn(A, T, T) -> T + Sync,
) -> Result<Array<T>> {
    let (shape, ndim) = broadcast_shape(a.shape(), b.shape())?;
    let (shape, ndim) = broadcast_shape(&shape[..ndim], c.shape())?;
    let shape = &shape[..ndim];
    let sa = broadcast_strides(a.shape(), a.layout.strides(), shape)?;
    let sb = broadcast_strides(b.shape(), b.layout.strides(), shape)?;
    let sc = broadcast_strides(c.shape(), c.layout.strides(), shape)?;
    let (a, b, c) = (
        (a.ptr, &sa[..ndim]),
        (b.ptr, &sb[..ndim]),
        (c.ptr, &sc[..ndim]),
    );
    // SAFETY: the inputs are valid views and broadcast to `shape`, the output is fresh memory.
    Ok(unsafe { Array::build(shape, |out, s| walk::ternary(shape, a, b, c, (out, s), f)) })
}

/// Elements of `x` where `condition` holds, of `y` elsewhere. The shapes broadcast. NumPy's name,
/// `where`, is a keyword in Rust.
///
/// ```
/// # use numers::{Array, less, where_};
/// let a = Array::from_vec(vec![1, -2, 3], &[3])?;
/// let zero = Array::from_vec(vec![0], &[])?;
/// assert_eq!(where_(&less(&a, &zero)?, &zero, &a)?.as_slice(), &[1, 0, 3]);
/// # Ok::<(), numers::Error>(())
/// ```
pub fn where_<T: Element>(
    condition: &impl AsView<bool>,
    x: &impl AsView<T>,
    y: &impl AsView<T>,
) -> Result<Array<T>> {
    let pick = |c, x, y| if c { x } else { y };
    zip3(condition.as_view(), x.as_view(), y.as_view(), pick)
}

/// The elements of `a`, limited to the range from `low` to `high`. The shapes broadcast.
///
/// ```
/// # use numers::{Array, clip};
/// let a = Array::from_vec(vec![1, 5, 9], &[3])?;
/// let (low, high) = (Array::from_vec(vec![2], &[])?, Array::from_vec(vec![6], &[])?);
/// assert_eq!(clip(&a, &low, &high)?.as_slice(), &[2, 5, 6]);
/// # Ok::<(), numers::Error>(())
/// ```
pub fn clip<T: Element>(
    a: &impl AsView<T>,
    low: &impl AsView<T>,
    high: &impl AsView<T>,
) -> Result<Array<T>> {
    zip3(a.as_view(), low.as_view(), high.as_view(), T::clip)
}

fn zip_assign<T: Copy>(a: &mut Array<T>, b: View<T>, f: impl Fn(T, T) -> T + Sync) -> Result<()> {
    let sb = broadcast_strides(b.shape(), b.layout.strides(), a.shape())?;
    let shape = a.shape().to_vec();
    let strides = a.view().layout.strides().to_vec();
    let p = a.as_mut_slice().as_mut_ptr();
    // SAFETY: `a` is borrowed mutably, so `b` is other memory. In and out are the same elements.
    unsafe {
        walk::binary(
            &shape,
            (p.cast_const(), &strides),
            (b.ptr, &sb[..shape.len()]),
            (p, &strides),
            f,
        )
    };
    Ok(())
}

macro_rules! functions {
    ($($(#[$doc:meta])* $name:ident: $bound:ident -> $out:tt, $f:expr;)*) => {$(
        $(#[$doc])*
        ///
        /// The shapes broadcast.
        pub fn $name<T: $bound>(a: &impl AsView<T>, b: &impl AsView<T>) -> Result<Array<functions!(@out $out)>> {
            zip(a.as_view(), b.as_view(), $f)
        }
    )*};
    (@out same) => { T };
    (@out bool) => { bool };
    (@out u8) => { u8 };
}

functions! {
    /// `a + b`. Integers wrap around, `bool` is a logical or.
    ///
    /// ```
    /// # use numers::{Array, add};
    /// let column = Array::from_vec(vec![10, 20], &[2, 1])?;
    /// let row = Array::from_vec(vec![1, 2, 3], &[3])?;
    /// assert_eq!(add(&column, &row)?.as_slice(), &[11, 12, 13, 21, 22, 23]);
    /// # Ok::<(), numers::Error>(())
    /// ```
    add: Element -> same, T::add;
    /// `a - b`. Integers wrap around.
    subtract: Number -> same, T::subtract;
    /// `a * b`. Integers wrap around, `bool` is a logical and.
    multiply: Element -> same, T::multiply;
    /// `a / b`
    divide: Float -> same, T::divide;
    /// Division rounded down. Integers divided by zero give 0.
    ///
    /// ```
    /// # use numers::{Array, floor_divide, remainder};
    /// let a = Array::from_vec(vec![7, -7], &[2])?;
    /// let b = Array::from_vec(vec![2], &[1])?;
    /// assert_eq!(floor_divide(&a, &b)?.as_slice(), &[3, -4]);
    /// assert_eq!(remainder(&a, &b)?.as_slice(), &[1, 1]);
    /// # Ok::<(), numers::Error>(())
    /// ```
    floor_divide: Number -> same, T::floor_divide;
    /// What [`floor_divide`] leaves. It has the sign of `b`, unlike `%` on numbers in Rust.
    remainder: Number -> same, T::remainder;
    /// C-style remainder (`%`), keeping the sign of `a`.
    fmod: Number -> same, T::fmod;
    /// `a` to the power of `b`. Integers wrap around.
    power: Number -> same, T::power;
    /// Greatest common divisor.
    gcd: Integer -> same, T::gcd;
    /// Least common multiple.
    lcm: Integer -> same, T::lcm;
    /// Step function: `0` where `a < 0`, `b` where `a == 0`, `1` where `a > 0`.
    heaviside: Float -> same, T::heaviside;
    /// `ln(exp(a) + exp(b))`, computed without overflow.
    logaddexp: Float -> same, T::logaddexp;
    /// `log2(2^a + 2^b)`, computed without overflow.
    logaddexp2: Float -> same, T::logaddexp2;
    /// Next representable float after `a` towards `b`.
    nextafter: Float -> same, T::nextafter;
    /// The larger elements. NaN if either is NaN, see [`fmax`].
    maximum: Element -> same, T::maximum;
    /// The smaller elements. NaN if either is NaN, see [`fmin`].
    minimum: Element -> same, T::minimum;
    /// The larger elements, ignoring NaN.
    fmax: Element -> same, T::fmax;
    /// The smaller elements, ignoring NaN.
    fmin: Element -> same, T::fmin;
    /// The angle of the point (`b`, `a`), in radians.
    arctan2: Float -> same, T::arctan2;
    /// `sqrt(a² + b²)` without overflow in between.
    hypot: Float -> same, T::hypot;
    /// The size of `a` with the sign of `b`.
    copysign: Float -> same, T::copysign;
    /// `a & b`
    bitwise_and: Bits -> same, T::bitwise_and;
    /// `a | b`
    bitwise_or: Bits -> same, T::bitwise_or;
    /// `a ^ b`
    bitwise_xor: Bits -> same, T::bitwise_xor;
    /// `a << b`. Shifting out all bits gives 0.
    left_shift: Integer -> same, T::left_shift;
    /// `a >> b`. Shifting out all bits gives 0, or -1 if `a` is negative.
    right_shift: Integer -> same, T::right_shift;
    /// `a == b`
    equal: Element -> bool, |a, b| a == b;
    /// `a != b`
    not_equal: Element -> bool, |a, b| a != b;
    /// `a < b`
    ///
    /// ```
    /// # use numers::{Array, less};
    /// let a = Array::from_vec(vec![1.0, 5.0, f64::NAN], &[3])?;
    /// let b = Array::from_vec(vec![2.0], &[1])?;
    /// assert_eq!(less(&a, &b)?.as_slice(), &[true, false, false]);
    /// # Ok::<(), numers::Error>(())
    /// ```
    less: Element -> bool, |a, b| a < b;
    /// `a <= b`
    less_equal: Element -> bool, |a, b| a <= b;
    /// `a > b`
    greater: Element -> bool, |a, b| a > b;
    /// `a >= b`
    greater_equal: Element -> bool, |a, b| a >= b;
    /// Whether both differ from zero.
    logical_and: Element -> bool, |a, b| a.truthy() & b.truthy();
    /// Whether either differs from zero.
    logical_or: Element -> bool, |a, b| a.truthy() | b.truthy();
    /// Whether exactly one differs from zero.
    logical_xor: Element -> bool, |a, b| a.truthy() ^ b.truthy();
}

macro_rules! methods {
    ($($bound:ident { $($(#[$doc:meta])* $name:ident -> $out:tt, $f:expr;)* })*) => {$(
        methods!(@impl $bound View<'_, T> { $($(#[$doc])* $name -> $out, $f;)* });
        methods!(@impl $bound Array<T> { $($(#[$doc])* $name -> $out, $f;)* });
    )*};
    (@impl $bound:ident $of:ty { $($(#[$doc:meta])* $name:ident -> $out:tt, $f:expr;)* }) => {
        impl<T: $bound> $of {$(
            $(#[$doc])*
            pub fn $name(&self) -> Array<functions!(@out $out)> {
                self.map($f)
            }
        )*}
    };
}

methods! {
    Element {
        /// Whether each element is zero.
        logical_not -> bool, |x: T| !x.truthy();
    }
    Number {
        /// The elements without their sign. The smallest integer stays as it is.
        absolute -> same, T::absolute;
        /// -1, 0 or 1; NaN for NaN.
        sign -> same, T::sign;
        /// `x * x`
        square -> same, |x: T| x.multiply(x);
    }
    Integer {
        /// Number of 1-bits in the magnitude of each element.
        bitwise_count -> u8, T::bitwise_count;
    }
    Float {
        /// The square root; NaN for negative numbers.
        sqrt -> same, T::sqrt;
        /// The cube root.
        cbrt -> same, T::cbrt;
        /// `1 / x`
        reciprocal -> same, T::reciprocal;
        /// e to the power of x.
        exp -> same, T::exp;
        /// 2 to the power of x.
        exp2 -> same, T::exp2;
        /// `exp(x) - 1`, exact for small x.
        expm1 -> same, T::expm1;
        /// The natural logarithm.
        log -> same, T::log;
        /// The logarithm to base 2.
        log2 -> same, T::log2;
        /// The logarithm to base 10.
        log10 -> same, T::log10;
        /// `log(1 + x)`, exact for small x.
        log1p -> same, T::log1p;
        /// The sine of x in radians.
        sin -> same, T::sin;
        /// The cosine of x in radians.
        cos -> same, T::cos;
        /// The tangent of x in radians.
        tan -> same, T::tan;
        /// The inverse sine, in radians.
        arcsin -> same, T::arcsin;
        /// The inverse cosine, in radians.
        arccos -> same, T::arccos;
        /// The inverse tangent, in radians. See [`arctan2`] for all four quadrants.
        arctan -> same, T::arctan;
        /// The hyperbolic sine.
        sinh -> same, T::sinh;
        /// The hyperbolic cosine.
        cosh -> same, T::cosh;
        /// The hyperbolic tangent.
        tanh -> same, T::tanh;
        /// The inverse hyperbolic sine.
        arcsinh -> same, T::arcsinh;
        /// The inverse hyperbolic cosine.
        arccosh -> same, T::arccosh;
        /// The inverse hyperbolic tangent.
        arctanh -> same, T::arctanh;
        /// Rounded down.
        floor -> same, T::floor;
        /// Rounded up.
        ceil -> same, T::ceil;
        /// Rounded towards zero.
        trunc -> same, T::trunc;
        /// Rounded to the nearest integer, halves to the even one.
        rint -> same, T::rint;
        /// Degrees to radians.
        radians -> same, T::radians;
        /// Radians to degrees.
        degrees -> same, T::degrees;
        /// Whether each element is NaN.
        isnan -> bool, T::isnan;
        /// Whether each element is infinite.
        isinf -> bool, T::isinf;
        /// Whether each element is neither infinite nor NaN.
        isfinite -> bool, T::isfinite;
        /// Whether the sign bit is set, as it is for -0.0.
        signbit -> bool, T::signbit;
        /// Distance between `x` and the nearest adjacent float.
        spacing -> same, T::spacing;
        /// Whether each element is `+inf`.
        isposinf -> bool, T::isposinf;
        /// Whether each element is `-inf`.
        isneginf -> bool, T::isneginf;
        /// Normalized sinc: `sin(pi * x) / (pi * x)`, `1` at `0`.
        sinc -> same, T::sinc;
        /// Modified Bessel function of the first kind, order 0.
        i0 -> same, T::i0;
    }
}

fn zip2<A: Copy, B: Copy, O1, O2>(
    a: View<A>,
    b: View<B>,
    f: impl Fn(A, B) -> (O1, O2) + Sync,
) -> Result<(Array<O1>, Array<O2>)> {
    let (shape, ndim) = broadcast_shape(a.shape(), b.shape())?;
    let shape = &shape[..ndim];
    let sa = broadcast_strides(a.shape(), a.layout.strides(), shape)?;
    let sb = broadcast_strides(b.shape(), b.layout.strides(), shape)?;
    // SAFETY: valid views broadcasting to `shape`; outputs are fresh arrays.
    Ok(unsafe {
        Array::build2(shape, |o1, s1, o2, s2| {
            walk::binary2(
                shape,
                (a.ptr, &sa[..ndim]),
                (b.ptr, &sb[..ndim]),
                (o1, s1),
                (o2, s2),
                f,
            )
        })
    })
}

/// `a` to the power of `b`, always computed and returned as `f64`.
///
/// ```
/// # use numers::{Array, float_power};
/// let a = Array::from_vec(vec![2i32, 3], &[2])?;
/// let b = Array::from_vec(vec![3i32, -1], &[2])?;
/// assert_eq!(float_power(&a, &b)?.as_slice(), &[8.0, 1.0 / 3.0]);
/// # Ok::<(), numers::Error>(())
/// ```
pub fn float_power<T: Cast<f64> + Copy>(
    a: &impl AsView<T>,
    b: &impl AsView<T>,
) -> Result<Array<f64>> {
    let (a, b) = (a.as_view(), b.as_view());
    let (shape, ndim) = broadcast_shape(a.shape(), b.shape())?;
    let shape = &shape[..ndim];
    let sa = broadcast_strides(a.shape(), a.layout.strides(), shape)?;
    let sb = broadcast_strides(b.shape(), b.layout.strides(), shape)?;
    // SAFETY: valid views broadcasting to `shape`; output is fresh memory.
    Ok(unsafe {
        Array::build(shape, |out, s| {
            walk::binary(
                shape,
                (a.ptr, &sa[..ndim]),
                (b.ptr, &sb[..ndim]),
                (out, s),
                |x: T, y: T| x.cast().powf(y.cast()),
            )
        })
    })
}

/// `a * 2^exp`, elementwise.
///
/// ```
/// # use numers::{Array, ldexp};
/// let a = Array::from_vec(vec![1.5f64, -0.5], &[2])?;
/// let e = Array::from_vec(vec![2i32, 3], &[2])?;
/// assert_eq!(ldexp(&a, &e)?.as_slice(), &[6.0, -4.0]);
/// # Ok::<(), numers::Error>(())
/// ```
pub fn ldexp<T: Float>(a: &impl AsView<T>, exp: &impl AsView<i32>) -> Result<Array<T>> {
    let (a, exp) = (a.as_view(), exp.as_view());
    let (shape, ndim) = broadcast_shape(a.shape(), exp.shape())?;
    let shape = &shape[..ndim];
    let sa = broadcast_strides(a.shape(), a.layout.strides(), shape)?;
    let sb = broadcast_strides(exp.shape(), exp.layout.strides(), shape)?;
    // SAFETY: valid views broadcasting to `shape`; output is fresh memory.
    Ok(unsafe {
        Array::build(shape, |out, s| {
            walk::binary(
                shape,
                (a.ptr, &sa[..ndim]),
                (exp.ptr, &sb[..ndim]),
                (out, s),
                T::ldexp,
            )
        })
    })
}

/// Elementwise quotient and remainder `(floor_divide(a, b), remainder(a, b))`.
///
/// ```
/// # use numers::{Array, divmod};
/// let a = Array::from_vec(vec![7, -7], &[2])?;
/// let b = Array::from_vec(vec![3], &[1])?;
/// let (q, r) = divmod(&a, &b)?;
/// assert_eq!(q.as_slice(), &[2, -3]);
/// assert_eq!(r.as_slice(), &[1, 2]);
/// # Ok::<(), numers::Error>(())
/// ```
pub fn divmod<T: Number>(a: &impl AsView<T>, b: &impl AsView<T>) -> Result<(Array<T>, Array<T>)> {
    zip2(a.as_view(), b.as_view(), |x: T, y: T| {
        (x.floor_divide(y), x.remainder(y))
    })
}

/// Decomposes each element into mantissa and binary exponent `(m, e)` with `x = m * 2^e`.
pub fn frexp<T: Float>(a: &impl AsView<T>) -> (Array<T>, Array<i32>) {
    a.as_view().frexp()
}

/// Decomposes each element into fractional and integer parts `(frac, int)`.
pub fn modf<T: Float>(a: &impl AsView<T>) -> (Array<T>, Array<T>) {
    a.as_view().modf()
}

impl<T: Float> View<'_, T> {
    /// Decomposes each element into mantissa and binary exponent `(m, e)`.
    pub fn frexp(&self) -> (Array<T>, Array<i32>) {
        // SAFETY: `self` is a valid view; outputs are fresh arrays.
        unsafe {
            Array::build2(self.shape(), |o1, s1, o2, s2| {
                walk::unary2(
                    self.shape(),
                    (self.ptr, self.layout.strides()),
                    (o1, s1),
                    (o2, s2),
                    T::frexp,
                )
            })
        }
    }

    /// Decomposes each element into fractional and integer parts `(frac, int)`.
    pub fn modf(&self) -> (Array<T>, Array<T>) {
        // SAFETY: `self` is a valid view; outputs are fresh arrays.
        unsafe {
            Array::build2(self.shape(), |o1, s1, o2, s2| {
                walk::unary2(
                    self.shape(),
                    (self.ptr, self.layout.strides()),
                    (o1, s1),
                    (o2, s2),
                    T::modf,
                )
            })
        }
    }

    /// Replaces NaN and infinities with the given finite values.
    pub fn nan_to_num(&self, nan: T, posinf: T, neginf: T) -> Array<T> {
        self.map(|x| {
            if x.isnan() {
                nan
            } else if x.isposinf() {
                posinf
            } else if x.isneginf() {
                neginf
            } else {
                x
            }
        })
    }

    /// Unwraps phase values along the last axis.
    pub fn unwrap(&self, discont: Option<f64>, period: f64) -> Array<T> {
        let axis = self.shape().len().saturating_sub(1);
        unwrap_axis(self, discont, axis, period).expect("valid axis")
    }
}

impl<T: Float> Array<T> {
    /// Decomposes each element into mantissa and binary exponent `(m, e)`.
    pub fn frexp(&self) -> (Array<T>, Array<i32>) {
        self.view().frexp()
    }

    /// Decomposes each element into fractional and integer parts `(frac, int)`.
    pub fn modf(&self) -> (Array<T>, Array<T>) {
        self.view().modf()
    }

    /// Replaces NaN and infinities with the given finite values.
    pub fn nan_to_num(&self, nan: T, posinf: T, neginf: T) -> Array<T> {
        self.view().nan_to_num(nan, posinf, neginf)
    }

    /// Unwraps phase values along the last axis.
    pub fn unwrap(&self, discont: Option<f64>, period: f64) -> Array<T> {
        self.view().unwrap(discont, period)
    }
}

impl<T: Number> View<'_, T> {
    /// Rounds each element to `decimals` decimal places using ties-to-even.
    pub fn round(&self, decimals: i32) -> Array<T> {
        let factor = 10f64.powi(decimals.abs());
        self.map(|x| x.round_decimals(decimals, factor))
    }
}

impl<T: Number> Array<T> {
    /// Rounds each element to `decimals` decimal places using ties-to-even.
    ///
    /// ```
    /// # use numers::Array;
    /// let a = Array::from_vec(vec![1.234f64, 2.5, 3.5], &[3])?;
    /// assert_eq!(a.round(0).as_slice(), &[1.0, 2.0, 4.0]);
    /// # Ok::<(), numers::Error>(())
    /// ```
    pub fn round(&self, decimals: i32) -> Array<T> {
        self.view().round(decimals)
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

/// Elementwise approximate equality `|a - b| <= atol + rtol * |b|`.
///
/// ```
/// # use numers::{Array, isclose};
/// let a = Array::from_vec(vec![1.0, f64::NAN], &[2])?;
/// let b = Array::from_vec(vec![1.0 + 1e-9, f64::NAN], &[2])?;
/// assert_eq!(isclose(&a, &b, 1e-5, 1e-8, true)?.as_slice(), &[true, true]);
/// # Ok::<(), numers::Error>(())
/// ```
pub fn isclose<T: Float>(
    a: &impl AsView<T>,
    b: &impl AsView<T>,
    rtol: f64,
    atol: f64,
    equal_nan: bool,
) -> Result<Array<bool>> {
    let (rtol, atol) = (T::from_f64(rtol), T::from_f64(atol));
    zip(a.as_view(), b.as_view(), |x, y| {
        close_elem(x, y, rtol, atol, equal_nan)
    })
}

/// Whether all elements of `a` and `b` match within `atol + rtol * |b|`.
pub fn allclose<T: Float>(
    a: &impl AsView<T>,
    b: &impl AsView<T>,
    rtol: f64,
    atol: f64,
    equal_nan: bool,
) -> Result<bool> {
    let (a, b) = (a.as_view(), b.as_view());
    let (shape, ndim) = broadcast_shape(a.shape(), b.shape())?;
    let shape = &shape[..ndim];
    let sa = broadcast_strides(a.shape(), a.layout.strides(), shape)?;
    let sb = broadcast_strides(b.shape(), b.layout.strides(), shape)?;
    let (rtol, atol) = (T::from_f64(rtol), T::from_f64(atol));
    let mut ok = true;
    walk(shape, [&sa[..ndim], &sb[..ndim]], |at, len, step| {
        if !ok {
            return;
        }
        // SAFETY: valid views broadcasting to `shape`.
        unsafe {
            let (pa, pb) = (a.ptr.offset(at[0]), b.ptr.offset(at[1]));
            for i in 0..len as isize {
                if !close_elem(
                    *pa.offset(i * step[0]),
                    *pb.offset(i * step[1]),
                    rtol,
                    atol,
                    equal_nan,
                ) {
                    ok = false;
                    return;
                }
            }
        }
    });
    Ok(ok)
}

/// Whether `a` and `b` have the same shape and equal elements.
///
/// ```
/// # use numers::{Array, array_equal};
/// let a = Array::from_vec(vec![1.0, f64::NAN], &[2])?;
/// assert!(!array_equal(&a, &a, false));
/// assert!(array_equal(&a, &a, true));
/// # Ok::<(), numers::Error>(())
/// ```
pub fn array_equal<T: Element>(a: &impl AsView<T>, b: &impl AsView<T>, equal_nan: bool) -> bool {
    let (a, b) = (a.as_view(), b.as_view());
    if a.shape() != b.shape() {
        return false;
    }
    let mut ok = true;
    walk(
        a.shape(),
        [a.layout.strides(), b.layout.strides()],
        |at, len, step| {
            if !ok {
                return;
            }
            // SAFETY: valid views of the same shape.
            unsafe {
                let (pa, pb) = (a.ptr.offset(at[0]), b.ptr.offset(at[1]));
                for i in 0..len as isize {
                    let (x, y) = (*pa.offset(i * step[0]), *pb.offset(i * step[1]));
                    #[allow(clippy::eq_op)]
                    let eq = (x == y) || (equal_nan && x != x && y != y);
                    if !eq {
                        ok = false;
                        return;
                    }
                }
            }
        },
    );
    ok
}

/// Whether `a` and `b` broadcast to a common shape and all elements are equal.
pub fn array_equiv<T: Element>(a: &impl AsView<T>, b: &impl AsView<T>) -> bool {
    let (a, b) = (a.as_view(), b.as_view());
    let Ok((shape, ndim)) = broadcast_shape(a.shape(), b.shape()) else {
        return false;
    };
    let shape = &shape[..ndim];
    let Ok(sa) = broadcast_strides(a.shape(), a.layout.strides(), shape) else {
        return false;
    };
    let Ok(sb) = broadcast_strides(b.shape(), b.layout.strides(), shape) else {
        return false;
    };
    let mut ok = true;
    walk(shape, [&sa[..ndim], &sb[..ndim]], |at, len, step| {
        if !ok {
            return;
        }
        // SAFETY: valid views broadcasting to `shape`.
        unsafe {
            let (pa, pb) = (a.ptr.offset(at[0]), b.ptr.offset(at[1]));
            for i in 0..len as isize {
                if *pa.offset(i * step[0]) != *pb.offset(i * step[1]) {
                    ok = false;
                    return;
                }
            }
        }
    });
    ok
}

/// Unwraps every row of `a` along `axis`. `a` and `out` may not overlap unless identical.
///
/// # Safety
/// As for [`crate::kernels::unary`].
pub unsafe fn unwrap_rows<T: Float>(
    shape: &[usize],
    axis: usize,
    a: (*const T, &[isize]),
    out: (*mut T, &[isize]),
    discont: f64,
    period: f64,
) {
    let n = shape[axis] as isize;
    if n == 0 {
        return;
    }
    let (sa, so) = (a.1[axis], out.1[axis]);
    let zero = T::from_f64(0.0);
    let period = T::from_f64(period);
    let half = period.divide(T::from_f64(2.0));
    let low = zero.subtract(half);
    let discont = T::from_f64(discont).maximum(half);
    // SAFETY: promised by caller.
    unsafe {
        rows(shape, axis, a, out, |pa, po| {
            let mut prev = *pa;
            po.write(prev);
            let mut acc = zero;
            for i in 1..n {
                let cur = *pa.offset(i * sa);
                let dd = cur.subtract(prev);
                let mut ddmod = (dd.subtract(low)).remainder(period).add(low);
                if ddmod == low && dd > zero {
                    ddmod = half;
                }
                let corr = if dd.absolute() < discont {
                    zero
                } else {
                    ddmod.subtract(dd)
                };
                acc = acc.add(corr);
                po.offset(i * so).write(cur.add(acc));
                prev = cur;
            }
        });
    }
}

/// Unwraps phase jumps along `axis` that exceed `max(discont, period / 2)`.
///
/// ```
/// # use numers::{Array, unwrap_axis};
/// let p = Array::from_vec(vec![0.0, 1.0, 2.0, -1.0, 0.0], &[5])?;
/// assert_eq!(unwrap_axis(&p, None, 0, 4.0)?.as_slice(), &[0.0, 1.0, 2.0, 3.0, 4.0]);
/// # Ok::<(), numers::Error>(())
/// ```
pub fn unwrap_axis<T: Float>(
    a: &impl AsView<T>,
    discont: Option<f64>,
    axis: usize,
    period: f64,
) -> Result<Array<T>> {
    let a = a.as_view();
    let shape = a.shape();
    if axis >= shape.len() {
        return Err(Error::AxisOutOfRange {
            axis,
            ndim: shape.len(),
        });
    }
    let discont = discont.unwrap_or(period / 2.0);
    // SAFETY: `a` is valid, `out` is fresh memory of the same shape.
    Ok(unsafe {
        Array::build(shape, |out, s| {
            unwrap_rows(
                shape,
                axis,
                (a.ptr, a.layout.strides()),
                (out, s),
                discont,
                period,
            );
        })
    })
}

fn or_panic<T>(a: &[usize], b: &[usize], f: impl FnOnce() -> Result<T>) -> T {
    f().unwrap_or_else(|e| panic!("{e}: {a:?} and {b:?}"))
}

macro_rules! operators {
    ($($trait:ident $method:ident $assign:ident $assign_method:ident: $bound:ident $f:ident [$($scalar:ident)*];)*) => {$(
        operators!(@arrays $trait $method $bound $f, &Array<T>, &Array<T>);
        operators!(@arrays $trait $method $bound $f, &Array<T>, Array<T>);
        operators!(@arrays $trait $method $bound $f, Array<T>, &Array<T>);
        operators!(@arrays $trait $method $bound $f, Array<T>, Array<T>);
        operators!(@scalar $trait $method $bound $f, &Array<T>);
        operators!(@scalar $trait $method $bound $f, Array<T>);
        $(
            operators!(@left $trait $method $bound $f, $scalar, &Array<$scalar>);
            operators!(@left $trait $method $bound $f, $scalar, Array<$scalar>);
        )*
        /// Panics if the shape of the right side does not broadcast to the left one.
        impl<T: $bound> ops::$assign<&Array<T>> for Array<T> {
            fn $assign_method(&mut self, other: &Array<T>) {
                let shape = self.shape().to_vec();
                or_panic(&shape, other.shape(), || zip_assign(self, other.view(), T::$f))
            }
        }
        impl<T: $bound> ops::$assign<T> for Array<T> {
            fn $assign_method(&mut self, other: T) {
                for x in self.as_mut_slice() {
                    *x = x.$f(other);
                }
            }
        }
    )*};
    (@arrays $trait:ident $method:ident $bound:ident $f:ident, $a:ty, $b:ty) => {
        /// Panics if the shapes do not broadcast; the function of this name returns an error instead.
        impl<T: $bound> ops::$trait<$b> for $a {
            type Output = Array<T>;
            fn $method(self, other: $b) -> Array<T> {
                or_panic(self.shape(), other.shape(), || zip(self.view(), other.view(), T::$f))
            }
        }
    };
    (@scalar $trait:ident $method:ident $bound:ident $f:ident, $a:ty) => {
        impl<T: $bound> ops::$trait<T> for $a {
            type Output = Array<T>;
            fn $method(self, other: T) -> Array<T> {
                self.map(|x| x.$f(other))
            }
        }
    };
    (@left $trait:ident $method:ident $bound:ident $f:ident, $t:ident, $b:ty) => {
        impl ops::$trait<$b> for $t {
            type Output = Array<$t>;
            fn $method(self, other: $b) -> Array<$t> {
                other.map(|x| <$t as $bound>::$f(self, x))
            }
        }
    };
}

operators! {
    Add add AddAssign add_assign: Element add [bool i8 i16 i32 i64 u8 u16 u32 u64 f32 f64];
    Sub sub SubAssign sub_assign: Number subtract [i8 i16 i32 i64 u8 u16 u32 u64 f32 f64];
    Mul mul MulAssign mul_assign: Element multiply [bool i8 i16 i32 i64 u8 u16 u32 u64 f32 f64];
    Div div DivAssign div_assign: Float divide [f32 f64];
    Rem rem RemAssign rem_assign: Number remainder [i8 i16 i32 i64 u8 u16 u32 u64 f32 f64];
    BitAnd bitand BitAndAssign bitand_assign: Bits bitwise_and [bool i8 i16 i32 i64 u8 u16 u32 u64];
    BitOr bitor BitOrAssign bitor_assign: Bits bitwise_or [bool i8 i16 i32 i64 u8 u16 u32 u64];
    BitXor bitxor BitXorAssign bitxor_assign: Bits bitwise_xor [bool i8 i16 i32 i64 u8 u16 u32 u64];
}

macro_rules! prefix {
    ($($trait:ident $method:ident $bound:ident $f:ident, $a:ty;)*) => {$(
        impl<T: $bound> ops::$trait for $a {
            type Output = Array<T>;
            fn $method(self) -> Array<T> {
                self.map(T::$f)
            }
        }
    )*};
}

prefix! {
    Neg neg Number negative, &Array<T>;
    Neg neg Number negative, Array<T>;
    Not not Bits invert, &Array<T>;
    Not not Bits invert, Array<T>;
}
