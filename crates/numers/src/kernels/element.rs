//! What one element can do. Everything follows NumPy where Rust and NumPy differ.

use std::cmp::Ordering;

mod sealed {
    pub trait Sealed {}
}

/// A type that arrays can hold: `bool`, the integers up to 64 bits, `f32` and `f64`.
pub trait Element:
    sealed::Sealed + Copy + Default + PartialEq + PartialOrd + Send + Sync + 'static
{
    /// Integers wrap around, `bool` is a logical or.
    fn add(self, other: Self) -> Self;
    /// Integers wrap around, `bool` is a logical and.
    fn multiply(self, other: Self) -> Self;
    /// Whether it differs from zero. NaN does.
    fn truthy(self) -> bool;

    /// The larger one, or NaN if either is NaN.
    #[inline(always)]
    #[allow(clippy::eq_op)] // only NaN differs from itself
    fn maximum(self, other: Self) -> Self {
        if self >= other || self != self {
            self
        } else {
            other
        }
    }
    /// The smaller one, or NaN if either is NaN.
    #[inline(always)]
    #[allow(clippy::eq_op)]
    fn minimum(self, other: Self) -> Self {
        if self <= other || self != self {
            self
        } else {
            other
        }
    }
    /// Limited to the range from `low` to `high`, or NaN if any of them is NaN.
    #[inline(always)]
    fn clip(self, low: Self, high: Self) -> Self {
        self.maximum(low).minimum(high)
    }
    /// The larger one. NaN only if both are.
    #[inline(always)]
    #[allow(clippy::eq_op)]
    fn fmax(self, other: Self) -> Self {
        if self >= other || other != other {
            self
        } else {
            other
        }
    }
    /// The smaller one. NaN only if both are.
    #[inline(always)]
    #[allow(clippy::eq_op)]
    fn fmin(self, other: Self) -> Self {
        if self <= other || other != other {
            self
        } else {
            other
        }
    }
}

/// Integers and floats.
pub trait Number: Element {
    fn subtract(self, other: Self) -> Self;
    fn negative(self) -> Self;
    fn absolute(self) -> Self;
    /// -1, 0 or 1; NaN for NaN.
    fn sign(self) -> Self;
    /// Rounds down, unlike `/` in Rust. Integers divided by zero give 0.
    fn floor_divide(self, other: Self) -> Self;
    /// Has the sign of the divisor, unlike `%` in Rust. Integers modulo zero give 0.
    fn remainder(self, other: Self) -> Self;
    /// C-style remainder (`%`), keeping the sign of the dividend. Integers modulo zero give 0.
    fn fmod(self, other: Self) -> Self;
    /// `fmod` that cannot be represented: integer modulo zero.
    fn fmod_fails(self, other: Self) -> bool;
    /// Integers wrap around; a negative exponent rounds the result towards zero.
    fn power(self, exponent: Self) -> Self;
    /// An integer division that has no correct result: by zero, or the smallest integer by -1.
    fn division_fails(self, other: Self) -> bool;
    /// An integer power that has no integer result.
    fn power_fails(exponent: Self) -> bool;
    /// Rounds to `decimals` decimal places using ties-to-even; `factor` is `10^|decimals|`.
    fn round_decimals(self, decimals: i32, factor: f64) -> Self;
}

/// `bool` and integers.
pub trait Bits: Element {
    fn bitwise_and(self, other: Self) -> Self;
    fn bitwise_or(self, other: Self) -> Self;
    fn bitwise_xor(self, other: Self) -> Self;
    fn invert(self) -> Self;
}

/// Integers.
pub trait Integer: Number + Bits {
    /// Shifting by the width of the type or more gives 0.
    fn left_shift(self, other: Self) -> Self;
    /// Shifting by the width of the type or more gives 0, or -1 for negative numbers.
    fn right_shift(self, other: Self) -> Self;
    /// Greatest common divisor.
    fn gcd(self, other: Self) -> Self;
    /// Least common multiple.
    fn lcm(self, other: Self) -> Self;
    /// Number of 1-bits in the magnitude (`unsigned_abs`), matching NumPy.
    fn bitwise_count(self) -> u8;
}

/// How elements are summed, averaged and sorted.
pub trait Reduce: Element + Cast<Self::Sum> + Cast<Self::Mean> + Cast<f64> {
    /// `i64` or `u64` for integers and `bool`, so that small integers do not overflow.
    type Sum: Number;
    /// `f64` for integers and `bool`.
    type Mean: Float + Cast<f64>;
    const ONE: Self::Sum;
    const FLOAT: bool;
    /// An unsigned integer of the same size: loops over conditions are fastest in that type.
    type Mask: Bits + Ord + Into<u64>;
    fn mask(condition: bool) -> Self::Mask;
    /// Numbers with the order of the elements, NaN last. Every element has its own, also -0.0.
    fn key(self) -> Self::Mask;
    fn from_key(key: Self::Mask) -> Self;
    /// Like `key`, but the same for -0.0 and 0.0, and for all NaN.
    #[inline(always)]
    fn rank(self) -> Self::Mask {
        self.key()
    }
    /// Whether this element is NaN (always false for non-floats).
    #[inline(always)]
    fn is_nan(self) -> bool {
        false
    }
    /// Quiet NaN for float types, `Self::default()` otherwise.
    #[inline(always)]
    fn quiet_nan() -> Self {
        Self::default()
    }
    /// No element is smaller.
    const LOWEST: Self;
    /// No element is larger.
    const HIGHEST: Self;
    /// `sum / count`
    fn average(sum: Self::Mean, count: f64) -> Self::Mean;
    /// Multiplies large matrices. `None` if a plain loop has to do.
    #[doc(hidden)]
    const GEMM: Option<Gemm<Self>> = None;
}

/// `([m, k, n], a, b, out)`, the matrices with the strides of their rows and columns.
#[doc(hidden)]
pub type Gemm<T> =
    unsafe fn([usize; 3], (*const T, [isize; 2]), (*const T, [isize; 2]), (*mut T, [isize; 2]));

macro_rules! reduce {
    ($($order:ident $t:ident $mask:ident: $sum:ident $mean:ident $low:expr, $high:expr $(, $gemm:ident)?;)*) => {$(
        impl Reduce for $t {
            type Sum = $sum;
            type Mean = $mean;
            type Mask = $mask;
            #[inline(always)]
            fn mask(condition: bool) -> $mask { condition as $mask }
            reduce!(@$order $t $mask);
            const ONE: $sum = 1 as $sum;
            const FLOAT: bool = !matches!(stringify!($sum).as_bytes()[0], b'i' | b'u');
            const LOWEST: $t = $low;
            const HIGHEST: $t = $high;
            fn average(sum: $mean, count: f64) -> $mean {
                (sum as f64 / count) as $mean
            }
            $(const GEMM: Option<Gemm<$t>> = Some(|[m, k, n], (a, sa), (b, sb), (out, so)| unsafe {
                let _ = stringify!($gemm); // only marks the types that have it
                let a = faer::MatRef::from_raw_parts(a, m, k, sa[0], sa[1]);
                let b = faer::MatRef::from_raw_parts(b, k, n, sb[0], sb[1]);
                let out = faer::MatMut::from_raw_parts_mut(out, m, n, so[0], so[1]);
                let product = || {
                    let par = faer::get_global_parallelism();
                    faer::linalg::matmul::matmul(out, faer::Accum::Replace, a, b, 1.0, par)
                };
                crate::kernels::par::faer(m * k * n >= crate::kernels::par::GEMM_THREADS, product)
            });)?
        }
    )*};
    (@int $t:ident $mask:ident) => {
        // For signed types this flips the sign bit, so that negative numbers come first.
        #[inline(always)]
        fn key(self) -> $mask { self as $mask ^ Self::LOWEST as $mask }
        #[inline(always)]
        fn from_key(key: $mask) -> $t { (key ^ Self::LOWEST as $mask) as $t }
    };
    (@bool $t:ident $mask:ident) => {
        #[inline(always)]
        fn key(self) -> $mask { self.truthy() as $mask }
        #[inline(always)]
        fn from_key(key: $mask) -> $t { (key != 0).into() }
    };
    (@float $t:ident $mask:ident) => {
        // With the sign bit flipped, and all bits for negative numbers, the bits have the order of
        // the numbers. Only NaN with a sign comes first; the subtraction wraps it around to the end.
        #[inline(always)]
        fn key(self) -> $mask {
            const SIGN: $mask = !($mask::MAX >> 1);
            let bits = self.to_bits();
            let ordered = if bits & SIGN == 0 { bits | SIGN } else { !bits };
            ordered.wrapping_sub(!$t::NEG_INFINITY.to_bits())
        }
        #[inline(always)]
        fn from_key(key: $mask) -> $t {
            const SIGN: $mask = !($mask::MAX >> 1);
            let ordered = key.wrapping_add(!$t::NEG_INFINITY.to_bits());
            $t::from_bits(if ordered & SIGN == 0 { !ordered } else { ordered ^ SIGN })
        }
        #[inline(always)]
        fn rank(self) -> $mask {
            (if self.is_nan() { $t::NAN } else { self + 0.0 }).key()
        }
        #[inline(always)]
        fn is_nan(self) -> bool {
            <$t>::is_nan(self)
        }
        #[inline(always)]
        fn quiet_nan() -> $t {
            <$t>::NAN
        }
    };
}
reduce! {
    int i8 u8: i64 f64 i8::MIN, i8::MAX; int i16 u16: i64 f64 i16::MIN, i16::MAX;
    int i32 u32: i64 f64 i32::MIN, i32::MAX; int i64 u64: i64 f64 i64::MIN, i64::MAX;
    int u8 u8: u64 f64 0, u8::MAX; int u16 u16: u64 f64 0, u16::MAX;
    int u32 u32: u64 f64 0, u32::MAX; int u64 u64: u64 f64 0, u64::MAX;
    float f32 u32: f32 f32 f32::NEG_INFINITY, f32::INFINITY, sgemm;
    float f64 u64: f64 f64 f64::NEG_INFINITY, f64::INFINITY, dgemm;
    bool bool u8: i64 f64 false, true; bool RawBool u8: i64 f64 RawBool(0), RawBool(1);
}

/// Conversion between element types, with the rules of `as`. Anything but zero is `true`.
pub trait Cast<U> {
    fn cast(self) -> U;
}

macro_rules! float_trait {
    ($($name:ident $(= $rust:ident)?,)* ; $($odd:ident $(= $odd_rust:ident)?,)*) => {
        /// `f32` and `f64`. The functions have their NumPy names.
        pub trait Float: Number {
            const MAX_FINITE: Self;
            const MIN_FINITE: Self;
            /// The nearest number of this type.
            fn from_f64(x: f64) -> Self;
            fn divide(self, other: Self) -> Self;
            fn arctan2(self, x: Self) -> Self;
            fn hypot(self, other: Self) -> Self;
            fn copysign(self, sign: Self) -> Self;
            fn reciprocal(self) -> Self;
            fn heaviside(self, h0: Self) -> Self;
            fn logaddexp(self, other: Self) -> Self;
            fn logaddexp2(self, other: Self) -> Self;
            fn nextafter(self, other: Self) -> Self;
            fn spacing(self) -> Self;
            fn ldexp(self, exp: i32) -> Self;
            fn frexp(self) -> (Self, i32);
            fn modf(self) -> (Self, Self);
            fn sinc(self) -> Self;
            fn i0(self) -> Self;
            fn isnan(self) -> bool;
            fn isinf(self) -> bool;
            fn isposinf(self) -> bool;
            fn isneginf(self) -> bool;
            fn isfinite(self) -> bool;
            fn signbit(self) -> bool;
            fn arcsinh(self) -> Self;
            fn arccosh(self) -> Self;
            fn arctanh(self) -> Self;
            fn exp(self) -> Self;
            fn log(self) -> Self;
            fn tanh(self) -> Self;
            $(fn $name(self) -> Self;)*
            $(fn $odd(self) -> Self;)*
        }
        float_trait!(@impl f32 $($name $(= $rust)?,)* ; $($odd $(= $odd_rust)?,)*);
        float_trait!(@impl f64 $($name $(= $rust)?,)* ; $($odd $(= $odd_rust)?,)*);
    };
    (@impl $t:ident $($name:ident $(= $rust:ident)?,)* ; $($odd:ident $(= $odd_rust:ident)?,)*) => {
        impl Float for $t {
            const MAX_FINITE: Self = <$t>::MAX;
            const MIN_FINITE: Self = <$t>::MIN;
            #[inline(always)] fn from_f64(x: f64) -> Self { x as $t }
            #[inline(always)] fn divide(self, other: Self) -> Self { self / other }
            #[inline(always)] fn arctan2(self, x: Self) -> Self { self.atan2(x) }
            #[inline(always)] fn hypot(self, other: Self) -> Self { <$t>::hypot(self, other) }
            #[inline(always)] fn copysign(self, sign: Self) -> Self { <$t>::copysign(self, sign) }
            #[inline(always)] fn reciprocal(self) -> Self { 1.0 / self }
            #[inline(always)]
            fn heaviside(self, h0: Self) -> Self {
                if self.is_nan() {
                    self
                } else if self == 0.0 {
                    h0
                } else if self < 0.0 {
                    0.0
                } else {
                    1.0
                }
            }
            #[inline]
            fn logaddexp(self, other: Self) -> Self {
                if self.is_nan() || other.is_nan() {
                    let inf = std::hint::black_box(<$t>::INFINITY);
                    std::hint::black_box(inf - inf);
                    return self + other;
                }
                if self == other {
                    self + <$t>::from_f64(std::f64::consts::LN_2)
                } else {
                    let tmp = self - other;
                    if tmp > 0.0 {
                        self + (-tmp).exp().ln_1p()
                    } else {
                        other + tmp.exp().ln_1p()
                    }
                }
            }
            #[inline]
            fn logaddexp2(self, other: Self) -> Self {
                if self.is_nan() || other.is_nan() {
                    let inf = std::hint::black_box(<$t>::INFINITY);
                    std::hint::black_box(inf - inf);
                    return self + other;
                }
                if self == other {
                    self + 1.0
                } else {
                    let tmp = self - other;
                    let log2e = <$t>::from_f64(std::f64::consts::LOG2_E);
                    if tmp > 0.0 {
                        self + (-tmp).exp2().ln_1p() * log2e
                    } else {
                        other + tmp.exp2().ln_1p() * log2e
                    }
                }
            }
            #[inline(always)]
            fn nextafter(self, other: Self) -> Self {
                float_trait!(@nextafter $t self other)
            }
            #[inline]
            fn spacing(self) -> Self {
                if !self.is_finite() {
                    // NumPy's spacing goes through the C library, and Windows' warns of NaN too.
                    if cfg!(windows) && self.is_nan() {
                        let inf = std::hint::black_box(<$t>::INFINITY);
                        std::hint::black_box(inf - inf);
                    }
                    return <$t>::NAN;
                }
                if self == 0.0 {
                    return <$t>::from_bits(1);
                }
                let a = self.abs();
                let next = a.next_up();
                if next.is_infinite() {
                    let mx = std::hint::black_box(<$t>::MAX);
                    std::hint::black_box(mx * mx);
                    <$t>::INFINITY.copysign(self)
                } else {
                    (next - a).copysign(self)
                }
            }
            #[inline(always)]
            fn ldexp(self, exp: i32) -> Self {
                float_trait!(@ldexp $t self exp)
            }
            #[inline]
            fn frexp(self) -> (Self, i32) {
                if self == 0.0 {
                    (self, 0)
                } else if !self.is_finite() {
                    // What the C library gives, so what NumPy gives: Windows' frexp says -1.
                    (self, if cfg!(windows) { -1 } else { 0 })
                } else {
                    float_trait!(@frexp $t self)
                }
            }
            #[inline]
            fn modf(self) -> (Self, Self) {
                if self.is_nan() {
                    (self, self)
                } else if self.is_infinite() {
                    ((0.0 as $t).copysign(self), self)
                } else {
                    let i = self.trunc();
                    let f = self - i;
                    (if f == 0.0 { (0.0 as $t).copysign(self) } else { f }, i)
                }
            }
            #[inline]
            fn sinc(self) -> Self {
                if self == 0.0 {
                    1.0
                } else {
                    let y = <$t>::from_f64(std::f64::consts::PI) * self;
                    y.sin() / y
                }
            }
            #[inline]
            fn i0(self) -> Self {
                let x = self.abs();
                if x <= 8.0 {
                    x.exp() * chbevl(x / 2.0 - 2.0, &I0_A)
                } else {
                    x.exp() * chbevl(32.0 / x - 2.0, &I0_B) / x.sqrt()
                }
            }
            #[inline(always)] fn isnan(self) -> bool { self.is_nan() }
            #[inline(always)] fn isinf(self) -> bool { self.is_infinite() }
            #[inline(always)] fn isposinf(self) -> bool { self == <$t>::INFINITY }
            #[inline(always)] fn isneginf(self) -> bool { self == <$t>::NEG_INFINITY }
            #[inline(always)] fn isfinite(self) -> bool { self.is_finite() }
            #[inline(always)] fn signbit(self) -> bool { self.is_sign_negative() }
            // SAFETY: these are plain C functions without preconditions.
            fn arcsinh(self) -> Self { if float_trait!(@tiny $t self) { self } else { unsafe { asinh(self as f64) as $t } } }
            fn arccosh(self) -> Self { unsafe { acosh(self as f64) as $t } }
            fn arctanh(self) -> Self { if float_trait!(@tiny $t self) { self } else { unsafe { atanh(self as f64) as $t } } }
            #[inline(always)] fn exp(self) -> Self { crate::kernels::math::Vector::exp_vector(self) }
            #[inline(always)] fn log(self) -> Self { crate::kernels::math::Vector::log_vector(self) }
            #[inline(always)] fn tanh(self) -> Self { crate::kernels::math::Vector::tanh_vector(self) }
            $(#[inline(always)] fn $name(self) -> Self { float_trait!(@call $t self $name $($rust)?) })*
            $(#[inline(always)] fn $odd(self) -> Self {
                if float_trait!(@tiny $t self) { self } else { float_trait!(@call $t self $odd $($odd_rust)?) }
            })*
        }
    };
    // Zero or subnormal, on the bits.
    (@tiny $t:ident $x:ident) => { ($x.to_bits() << 1) < (<$t>::MIN_POSITIVE.to_bits() << 1) };
    (@call $t:ident $x:ident $name:ident $rust:ident) => { <$t>::$rust($x) };
    (@call $t:ident $x:ident $name:ident) => { <$t>::$name($x) };
    (@nextafter f32 $x:ident $y:ident) => { unsafe { nextafterf($x, $y) } };
    (@nextafter f64 $x:ident $y:ident) => { unsafe { nextafter($x, $y) } };
    // MSVC has no ldexpf or frexpf to link. Through f64 the results are the same: exact, or rounded once.
    (@ldexp f32 $x:ident $e:ident) => { unsafe { ldexp($x as f64, $e) as f32 } };
    (@ldexp f64 $x:ident $e:ident) => { unsafe { ldexp($x, $e) } };
    (@frexp f32 $x:ident) => {{
        let mut e = 0;
        let m = unsafe { frexp($x as f64, &mut e) };
        (m as f32, e)
    }};
    (@frexp f64 $x:ident) => {{
        let mut e = 0;
        let m = unsafe { frexp($x, &mut e) };
        (m, e)
    }};
}

// From the C library, like everything else here that is not exact. Rust has its own formulas for
// these three, which overflow for large numbers.
unsafe extern "C" {
    fn asinh(x: f64) -> f64;
    fn acosh(x: f64) -> f64;
    fn atanh(x: f64) -> f64;
    fn nextafter(x: f64, y: f64) -> f64;
    fn nextafterf(x: f32, y: f32) -> f32;
    fn ldexp(x: f64, exp: std::ffi::c_int) -> f64;
    fn frexp(x: f64, exp: *mut std::ffi::c_int) -> f64;
}

/// Chebyshev evaluation, matching NumPy's `i0` (`_chbevl`) for Cephes Bessel I0.
#[inline]
fn chbevl<T: Float>(x: T, vals: &[f64]) -> T {
    let mut b0 = T::from_f64(vals[0]);
    let mut b1 = T::from_f64(0.0);
    let mut b2 = b1;
    for &v in &vals[1..] {
        b2 = b1;
        b1 = b0;
        b0 = x.multiply(b1).subtract(b2).add(T::from_f64(v));
    }
    T::from_f64(0.5).multiply(b0.subtract(b2))
}

const I0_A: [f64; 30] = [
    -4.4153416464793395e-18,
    3.3307945188222384e-17,
    -2.431279846547955e-16,
    1.715391285555133e-15,
    -1.1685332877993451e-14,
    7.676185498604936e-14,
    -4.856446783111929e-13,
    2.95505266312964e-12,
    -1.726826291441556e-11,
    9.675809035373237e-11,
    -5.189795601635263e-10,
    2.6598237246823866e-09,
    -1.300025009986248e-08,
    6.046995022541919e-08,
    -2.670793853940612e-07,
    1.1173875391201037e-06,
    -4.4167383584587505e-06,
    1.6448448070728896e-05,
    -5.754195010082104e-05,
    0.00018850288509584165,
    -0.0005763755745385824,
    0.0016394756169413357,
    -0.004324309995050576,
    0.010546460394594998,
    -0.02373741480589947,
    0.04930528423967071,
    -0.09490109704804764,
    0.17162090152220877,
    -0.3046826723431984,
    0.6767952744094761,
];

const I0_B: [f64; 25] = [
    -7.233180487874754e-18,
    -4.830504485944182e-18,
    4.46562142029676e-17,
    3.461222867697461e-17,
    -2.8276239805165836e-16,
    -3.425485619677219e-16,
    1.7725601330565263e-15,
    3.8116806693526224e-15,
    -9.554846698828307e-15,
    -4.150569347287222e-14,
    1.54008621752141e-14,
    3.8527783827421426e-13,
    7.180124451383666e-13,
    -1.7941785315068062e-12,
    -1.3215811840447713e-11,
    -3.1499165279632416e-11,
    1.1889147107846439e-11,
    4.94060238822497e-10,
    3.3962320257083865e-09,
    2.266668990498178e-08,
    2.0489185894690638e-07,
    2.8913705208347567e-06,
    6.889758346916825e-05,
    0.0033691164782556943,
    0.8044904110141088,
];

float_trait! {
    sqrt, cbrt,
    exp2, log2, log10,
    sin, cos, arccos = acos,
    cosh,
    floor, ceil, trunc, rint = round_ties_even,
    radians = to_radians, degrees = to_degrees,
    ;
    // f(x) = x for zero and subnormal x: these give x itself there. The C library raises the
    // underflow error for them, NumPy does not.
    expm1 = exp_m1, log1p = ln_1p, tan, arcsin = asin, arctan = atan, sinh,
}

macro_rules! floats {
    ($($t:ident)*) => {$(
        impl sealed::Sealed for $t {}
        impl Element for $t {
            #[inline(always)] fn add(self, other: Self) -> Self { self + other }
            #[inline(always)] fn multiply(self, other: Self) -> Self { self * other }
            #[inline(always)] fn truthy(self) -> bool { self != 0.0 }
        }
        impl Number for $t {
            #[inline(always)] fn subtract(self, other: Self) -> Self { self - other }
            #[inline(always)] fn negative(self) -> Self { -self }
            #[inline(always)] fn absolute(self) -> Self { self.abs() }
            #[inline(always)]
            fn sign(self) -> Self {
                if self > 0.0 { 1.0 } else if self < 0.0 { -1.0 } else if self == 0.0 { 0.0 } else { self }
            }
            #[inline]
            fn floor_divide(self, other: Self) -> Self {
                if other == 0.0 {
                    return self / other;
                }
                let modulo = self % other;
                let mut div = (self - modulo) / other;
                if modulo != 0.0 && (other < 0.0) != (modulo < 0.0) {
                    div -= 1.0;
                }
                if div == 0.0 {
                    return (0.0 as $t).copysign(self / other);
                }
                let floor = div.floor();
                if div - floor > 0.5 { floor + 1.0 } else { floor }
            }
            #[inline]
            fn remainder(self, other: Self) -> Self {
                let modulo = self % other;
                if other == 0.0 {
                    return modulo;
                }
                // NumPy finds the quotient too and warns when it overflows; the C library's fmod
                // raises the same errors on Linux only.
                std::hint::black_box(self.floor_divide(other));
                if modulo == 0.0 {
                    (0.0 as $t).copysign(other)
                } else if (other < 0.0) != (modulo < 0.0) {
                    modulo + other
                } else {
                    modulo
                }
            }
            #[inline(always)] fn fmod(self, other: Self) -> Self { self % other }
            #[inline(always)] fn fmod_fails(self, _: Self) -> bool { false }
            #[inline(always)] fn power(self, exponent: Self) -> Self { self.powf(exponent) }
            #[inline(always)] fn division_fails(self, _: Self) -> bool { false }
            #[inline(always)] fn power_fails(_: Self) -> bool { false }
            #[inline]
            fn round_decimals(self, decimals: i32, factor: f64) -> Self {
                if decimals == 0 {
                    self.round_ties_even()
                } else if decimals > 0 {
                    let s = factor as $t;
                    (self * s).round_ties_even() / s
                } else {
                    let s = factor as $t;
                    (self / s).round_ties_even() * s
                }
            }
        }
    )*};
}
floats!(f32 f64);

macro_rules! integers {
    ($($t:ident $signed:tt,)*) => {$(
        impl sealed::Sealed for $t {}
        impl Element for $t {
            #[inline(always)] fn add(self, other: Self) -> Self { self.wrapping_add(other) }
            #[inline(always)] fn multiply(self, other: Self) -> Self { self.wrapping_mul(other) }
            #[inline(always)] fn truthy(self) -> bool { self != 0 }
        }
        impl Number for $t {
            #[inline(always)] fn subtract(self, other: Self) -> Self { self.wrapping_sub(other) }
            #[inline(always)] fn negative(self) -> Self { self.wrapping_neg() }
            #[inline(always)] fn absolute(self) -> Self { integers!(@abs $signed self) }
            #[inline(always)]
            fn sign(self) -> Self {
                (self > 0) as $t - integers!(@negative $signed self) as $t
            }
            #[inline]
            fn floor_divide(self, other: Self) -> Self {
                if other == 0 {
                    return 0;
                }
                let (div, modulo) = (self.wrapping_div(other), self.wrapping_rem(other));
                let down = modulo != 0 && integers!(@negative $signed modulo) != integers!(@negative $signed other);
                if down { div.wrapping_sub(1) } else { div }
            }
            #[inline]
            fn remainder(self, other: Self) -> Self {
                if other == 0 {
                    return 0;
                }
                let modulo = self.wrapping_rem(other);
                let wrong = modulo != 0 && integers!(@negative $signed modulo) != integers!(@negative $signed other);
                if wrong { modulo + other } else { modulo }
            }
            #[inline(always)]
            fn fmod(self, other: Self) -> Self {
                if other == 0 { 0 } else { self.wrapping_rem(other) }
            }
            #[inline(always)]
            fn fmod_fails(self, other: Self) -> bool {
                other == 0
            }
            fn power(self, exponent: Self) -> Self {
                if Self::power_fails(exponent) {
                    return match self {
                        1 => 1,
                        // -1 to an even or odd power
                        _ if self.wrapping_add(1) == 0 => if exponent % 2 == 0 { 1 } else { self },
                        _ => 0,
                    };
                }
                let (mut base, mut e, mut result) = (self, exponent, 1 as $t);
                while e != 0 {
                    if e & 1 == 1 {
                        result = result.wrapping_mul(base);
                    }
                    base = base.wrapping_mul(base);
                    e >>= 1;
                }
                result
            }
            #[inline(always)]
            fn division_fails(self, other: Self) -> bool {
                other == 0 || self.checked_div(other).is_none()
            }
            #[inline(always)] fn power_fails(exponent: Self) -> bool { integers!(@negative $signed exponent) }
            #[inline]
            fn round_decimals(self, decimals: i32, factor: f64) -> Self {
                if decimals >= 0 {
                    self
                } else {
                    ((self as f64 / factor).round_ties_even() * factor) as i128 as $t
                }
            }
        }
        impl Bits for $t {
            #[inline(always)] fn bitwise_and(self, other: Self) -> Self { self & other }
            #[inline(always)] fn bitwise_or(self, other: Self) -> Self { self | other }
            #[inline(always)] fn bitwise_xor(self, other: Self) -> Self { self ^ other }
            #[inline(always)] fn invert(self) -> Self { !self }
        }
        impl Integer for $t {
            #[inline(always)]
            fn left_shift(self, other: Self) -> Self {
                if (other as u64) < <$t>::BITS as u64 { self << other } else { 0 }
            }
            #[inline(always)]
            fn right_shift(self, other: Self) -> Self {
                let last = <$t>::BITS - 1;
                if (other as u64) <= last as u64 { self >> other } else { self >> last >> 1u32.min(last) }
            }
            #[inline]
            fn gcd(self, other: Self) -> Self {
                let ua = integers!(@uabs $signed self);
                let ub = integers!(@uabs $signed other);
                gcd_u64(ua, ub) as $t
            }
            #[inline]
            fn lcm(self, other: Self) -> Self {
                let ua = integers!(@uabs $signed self);
                let ub = integers!(@uabs $signed other);
                if ua == 0 || ub == 0 {
                    0
                } else {
                    (ua / gcd_u64(ua, ub)).wrapping_mul(ub) as $t
                }
            }
            #[inline(always)]
            fn bitwise_count(self) -> u8 {
                integers!(@uabs $signed self).count_ones() as u8
            }
        }
    )*};
    (@abs signed $x:ident) => { $x.wrapping_abs() };
    (@abs unsigned $x:ident) => { $x };
    (@uabs signed $x:ident) => { $x.unsigned_abs() as u64 };
    (@uabs unsigned $x:ident) => { $x as u64 };
    (@negative signed $x:ident) => { ($x < 0) };
    (@negative unsigned $x:ident) => {{
        let _ = $x;
        false
    }};
}
integers! {
    i8 signed, i16 signed, i32 signed, i64 signed,
    u8 unsigned, u16 unsigned, u32 unsigned, u64 unsigned,
}

#[inline]
fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

/// A NumPy `bool`. Unlike in Rust, any non-zero byte means true.
#[derive(Clone, Copy, Default)]
#[repr(transparent)]
pub struct RawBool(pub u8);

impl From<RawBool> for bool {
    #[inline(always)]
    fn from(x: RawBool) -> bool {
        x.0 != 0
    }
}
impl From<bool> for RawBool {
    #[inline(always)]
    fn from(x: bool) -> RawBool {
        RawBool(x as u8)
    }
}
impl PartialEq for RawBool {
    #[inline(always)]
    fn eq(&self, other: &Self) -> bool {
        bool::from(*self) == bool::from(*other)
    }
}
impl PartialOrd for RawBool {
    #[inline(always)]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        bool::from(*self).partial_cmp(&bool::from(*other))
    }
}

macro_rules! bools {
    ($($t:ident)*) => {$(
        impl sealed::Sealed for $t {}
        impl Element for $t {
            #[inline(always)] fn add(self, other: Self) -> Self { self.bitwise_or(other) }
            #[inline(always)] fn multiply(self, other: Self) -> Self { self.bitwise_and(other) }
            #[inline(always)] fn truthy(self) -> bool { self.into() }
        }
        impl Bits for $t {
            #[inline(always)] fn bitwise_and(self, other: Self) -> Self { (self.truthy() & other.truthy()).into() }
            #[inline(always)] fn bitwise_or(self, other: Self) -> Self { (self.truthy() | other.truthy()).into() }
            #[inline(always)] fn bitwise_xor(self, other: Self) -> Self { (self.truthy() ^ other.truthy()).into() }
            #[inline(always)] fn invert(self) -> Self { (!self.truthy()).into() }
        }
        impl Cast<$t> for $t {
            #[inline(always)] fn cast(self) -> $t { self }
        }
        bools!(@cast $t i8 i16 i32 i64 u8 u16 u32 u64 f32 f64);
    )*};
    (@cast $t:ident $($n:ident)*) => {$(
        impl Cast<$n> for $t {
            #[inline(always)] fn cast(self) -> $n { self.truthy() as u8 as $n }
        }
        impl Cast<$t> for $n {
            #[inline(always)] fn cast(self) -> $t { self.truthy().into() }
        }
    )*};
}
bools!(bool RawBool);

macro_rules! casts {
    ($($from:ident)*) => { $(casts!(@to $from i8 i16 i32 i64 u8 u16 u32 u64 f32 f64);)* };
    (@to $from:ident $($to:ident)*) => {$(
        impl Cast<$to> for $from {
            #[inline(always)] fn cast(self) -> $to { self as $to }
        }
    )*};
}
casts!(i8 i16 i32 i64 u8 u16 u32 u64 f32 f64);
