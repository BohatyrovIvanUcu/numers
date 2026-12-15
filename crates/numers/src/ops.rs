use std::ops;

use crate::walk::{self, broadcast_shape, broadcast_strides};
use crate::{Array, AsView, Bits, Element, Float, Integer, Number, Result, View};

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
    /// `a` to the power of `b`. Integers wrap around.
    power: Number -> same, T::power;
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
    }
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
