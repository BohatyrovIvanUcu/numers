//! Complex number type (`Complex<T>`) and complex array operations.

use std::cmp::Ordering;
use std::ops::{Add, AddAssign, Div, Mul, MulAssign, Neg, Sub, SubAssign};

use crate::kernels::element::{Float, RawBool};
use crate::kernels::sort::rows;
use crate::kernels::typed::{Array, AsView};
use crate::kernels::walk;
use crate::{Error, MAX_NDIM, Result};

/// A complex number with `#[repr(C)]` memory layout matching NumPy's `complex64` / `complex128`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Complex<T> {
    pub re: T,
    pub im: T,
}

impl<T> Complex<T> {
    /// Creates a new complex number `re + im * i`.
    #[inline(always)]
    pub const fn new(re: T, im: T) -> Self {
        Self { re, im }
    }
}

impl<T: ComplexFloat> Complex<T> {
    /// Zero (`0 + 0i`).
    #[inline(always)]
    pub fn zero() -> Self {
        Self::new(T::ZERO, T::ZERO)
    }

    /// Complex conjugate `re - im * i`.
    #[inline(always)]
    pub fn conj(self) -> Self {
        Self::new(self.re, -self.im)
    }

    /// Squared Euclidean norm `re^2 + im^2`.
    #[inline(always)]
    pub fn norm_sq(self) -> T {
        self.re * self.re + self.im * self.im
    }

    /// Magnitude `hypot(re, im)`.
    #[inline(always)]
    pub fn abs(self) -> T {
        Float::hypot(self.re, self.im)
    }

    /// Principal phase angle in `(-pi, pi]`, matching NumPy's `arctan2(im, re)`.
    #[inline(always)]
    pub fn arg(self) -> T {
        self.im.atan2_val(self.re)
    }

    /// Construct from polar coordinates `r * (cos(theta) + i sin(theta))`.
    #[inline(always)]
    pub fn from_polar(r: T, theta: T) -> Self {
        let (s, c) = theta.sin_cos_val();
        Self::new(r * c, r * s)
    }

    /// Whether either component is NaN.
    #[inline(always)]
    pub fn is_nan(self) -> bool {
        self.re.is_nan_val() || self.im.is_nan_val()
    }
}

impl<T: ComplexFloat> Add for Complex<T> {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        Self::new(self.re + rhs.re, self.im + rhs.im)
    }
}

impl<T: ComplexFloat> AddAssign for Complex<T> {
    #[inline(always)]
    fn add_assign(&mut self, rhs: Self) {
        self.re = self.re + rhs.re;
        self.im = self.im + rhs.im;
    }
}

impl<T: ComplexFloat> Sub for Complex<T> {
    type Output = Self;
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        Self::new(self.re - rhs.re, self.im - rhs.im)
    }
}

impl<T: ComplexFloat> SubAssign for Complex<T> {
    #[inline(always)]
    fn sub_assign(&mut self, rhs: Self) {
        self.re = self.re - rhs.re;
        self.im = self.im - rhs.im;
    }
}

impl<T: ComplexFloat> Mul for Complex<T> {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        Self::new(
            self.re * rhs.re - self.im * rhs.im,
            self.re * rhs.im + self.im * rhs.re,
        )
    }
}

impl<T: ComplexFloat> MulAssign for Complex<T> {
    #[inline(always)]
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}

impl<T: ComplexFloat> Mul<T> for Complex<T> {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: T) -> Self {
        Self::new(self.re * rhs, self.im * rhs)
    }
}

impl<T: ComplexFloat> Div for Complex<T> {
    type Output = Self;
    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        let d = rhs.norm_sq();
        Self::new(
            (self.re * rhs.re + self.im * rhs.im) / d,
            (self.im * rhs.re - self.re * rhs.im) / d,
        )
    }
}

impl<T: ComplexFloat> Neg for Complex<T> {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        Self::new(-self.re, -self.im)
    }
}

mod sealed {
    pub trait Sealed {}
    impl Sealed for f32 {}
    impl Sealed for f64 {}
}

/// Real floating-point scalar types (`f32`, `f64`) supported by [`Complex<T>`] and FFTs.
pub trait ComplexFloat:
    sealed::Sealed
    + Float
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
    + PartialOrd
{
    const ZERO: Self;
    const ONE: Self;
    const HALF: Self;
    const PI_VAL: Self;
    const RAD_TO_DEG: Self;
    const EPSILON_F64: f64;

    fn from_f64_val(v: f64) -> Self;
    fn to_f64_val(self) -> f64;
    fn abs_val(self) -> Self;
    fn atan2_val(self, x: Self) -> Self;
    fn sin_cos_val(self) -> (Self, Self);
    fn is_nan_val(self) -> bool;
    fn cos_sin_f64(angle: f64) -> (Self, Self);
}

impl ComplexFloat for f32 {
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;
    const HALF: Self = 0.5;
    const PI_VAL: Self = std::f32::consts::PI;
    const RAD_TO_DEG: Self = (180.0 / std::f64::consts::PI) as f32;
    const EPSILON_F64: f64 = f32::EPSILON as f64;

    #[inline(always)]
    fn from_f64_val(v: f64) -> Self {
        v as f32
    }
    #[inline(always)]
    fn to_f64_val(self) -> f64 {
        self as f64
    }
    #[inline(always)]
    fn abs_val(self) -> Self {
        self.abs()
    }
    #[inline(always)]
    fn atan2_val(self, x: Self) -> Self {
        self.atan2(x)
    }
    #[inline(always)]
    fn sin_cos_val(self) -> (Self, Self) {
        self.sin_cos()
    }
    #[inline(always)]
    fn is_nan_val(self) -> bool {
        self.is_nan()
    }
    #[inline(always)]
    fn cos_sin_f64(angle: f64) -> (Self, Self) {
        let (s, c) = angle.sin_cos();
        (c as f32, s as f32)
    }
}

impl ComplexFloat for f64 {
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;
    const HALF: Self = 0.5;
    const PI_VAL: Self = std::f64::consts::PI;
    const RAD_TO_DEG: Self = 180.0 / std::f64::consts::PI;
    const EPSILON_F64: f64 = f64::EPSILON;

    #[inline(always)]
    fn from_f64_val(v: f64) -> Self {
        v
    }
    #[inline(always)]
    fn to_f64_val(self) -> f64 {
        self
    }
    #[inline(always)]
    fn abs_val(self) -> Self {
        self.abs()
    }
    #[inline(always)]
    fn atan2_val(self, x: Self) -> Self {
        self.atan2(x)
    }
    #[inline(always)]
    fn sin_cos_val(self) -> (Self, Self) {
        self.sin_cos()
    }
    #[inline(always)]
    fn is_nan_val(self) -> bool {
        self.is_nan()
    }
    #[inline(always)]
    fn cos_sin_f64(angle: f64) -> (Self, Self) {
        let (s, c) = angle.sin_cos();
        (c, s)
    }
}

#[inline]
fn cmp_float_nan_last<T: ComplexFloat>(a: T, b: T) -> Ordering {
    match (a.is_nan_val(), b.is_nan_val()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        (false, false) => a.partial_cmp(&b).unwrap_or(Ordering::Equal),
    }
}

/// NumPy-compatible lexicographic ordering `(re, im)` with any NaN sorted last (`-0.0 == +0.0`).
#[inline]
pub fn cmp_complex<T: ComplexFloat>(a: &Complex<T>, b: &Complex<T>) -> Ordering {
    match (a.is_nan(), b.is_nan()) {
        (false, true) => Ordering::Less,
        (true, false) => Ordering::Greater,
        _ => cmp_float_nan_last(a.re, b.re).then_with(|| cmp_float_nan_last(a.im, b.im)),
    }
}

/// Computes `angle` for strided complex elements.
///
/// # Safety
/// Same requirements as [`crate::kernels::unary`].
pub unsafe fn angle_complex_raw<T: ComplexFloat>(
    shape: &[usize],
    a: (*const Complex<T>, &[isize]),
    out: (*mut T, &[isize]),
    deg: bool,
) {
    unsafe {
        walk::unary(shape, a, out, |z| {
            let v = z.im.atan2_val(z.re);
            if deg { v * T::RAD_TO_DEG } else { v }
        });
    }
}

/// Computes `angle` for strided real floating-point elements (`atan2(+0.0, re)`).
///
/// # Safety
/// Same requirements as [`crate::kernels::unary`].
pub unsafe fn angle_real_raw<T: ComplexFloat>(
    shape: &[usize],
    a: (*const T, &[isize]),
    out: (*mut T, &[isize]),
    deg: bool,
) {
    unsafe {
        walk::unary(shape, a, out, |re| {
            let v = T::ZERO.atan2_val(re);
            if deg { v * T::RAD_TO_DEG } else { v }
        });
    }
}

/// Computes complex conjugate for strided complex elements.
///
/// # Safety
/// Same requirements as [`crate::kernels::unary`].
pub unsafe fn conj_raw<T: ComplexFloat>(
    shape: &[usize],
    a: (*const Complex<T>, &[isize]),
    out: (*mut Complex<T>, &[isize]),
) {
    unsafe {
        walk::unary(shape, a, out, Complex::conj);
    }
}

/// Computes `iscomplex` (`im != 0`) for strided complex elements.
///
/// # Safety
/// Same requirements as [`crate::kernels::unary`].
pub unsafe fn iscomplex_raw<T: ComplexFloat>(
    shape: &[usize],
    a: (*const Complex<T>, &[isize]),
    out: (*mut RawBool, &[isize]),
) {
    unsafe {
        walk::unary(shape, a, out, |z| RawBool::from(z.im != T::ZERO));
    }
}

/// Computes `isreal` (`im == 0`) for strided complex elements.
///
/// # Safety
/// Same requirements as [`crate::kernels::unary`].
pub unsafe fn isreal_raw<T: ComplexFloat>(
    shape: &[usize],
    a: (*const Complex<T>, &[isize]),
    out: (*mut RawBool, &[isize]),
) {
    unsafe {
        walk::unary(shape, a, out, |z| RawBool::from(z.im == T::ZERO));
    }
}

/// Returns `true` iff every element satisfies `|im| < tol` (using `tol * eps` if `tol > 1.0`).
///
/// # Safety
/// Every element reachable via `shape` and `a` must be valid for reads.
pub unsafe fn all_imag_close_raw<T: ComplexFloat>(
    shape: &[usize],
    a: (*const Complex<T>, &[isize]),
    tol: f64,
) -> bool {
    let thresh = if tol > 1.0 { T::EPSILON_F64 * tol } else { tol };
    let Some(plan) = walk::Plan::new(shape, [a.1]) else {
        return true;
    };
    let mut ok = true;
    plan.range(0, plan.len(), |at, len, step| {
        if !ok {
            return;
        }
        let ptr = unsafe { a.0.offset(at[0]) };
        let s = step[0];
        for i in 0..len as isize {
            let z = unsafe { *ptr.offset(i * s) };
            if z.im.abs_val().to_f64_val().partial_cmp(&thresh) != Some(Ordering::Less) {
                ok = false;
                return;
            }
        }
    });
    ok
}

/// Sorts complex rows along `axis` using NumPy's `(re, im)` order with NaNs last.
///
/// # Safety
/// Same requirements as [`crate::kernels::unary`].
pub unsafe fn sort_complex_rows<T: ComplexFloat>(
    shape: &[usize],
    axis: usize,
    a: (*const Complex<T>, &[isize]),
    out: (*mut Complex<T>, &[isize]),
) {
    let (n, sa, so) = (shape[axis] as isize, a.1[axis], out.1[axis]);
    let mut scratch = Vec::with_capacity(n as usize);
    unsafe {
        rows(shape, axis, a, out, |src, dst| {
            scratch.clear();
            for i in 0..n {
                scratch.push(*src.offset(i * sa));
            }
            scratch.sort_unstable_by(cmp_complex);
            for (i, &val) in scratch.iter().enumerate() {
                dst.offset(i as isize * so).write(val);
            }
        });
    }
}

fn c_strides(shape: &[usize]) -> [isize; MAX_NDIM] {
    let mut out = [0isize; MAX_NDIM];
    let mut step = 1isize;
    for i in (0..shape.len()).rev() {
        out[i] = step;
        step *= shape[i] as isize;
    }
    out
}

/// Returns the complex conjugate of every element.
pub fn conj<T: ComplexFloat>(a: impl AsView<Complex<T>>) -> Array<Complex<T>> {
    let v = a.as_view();
    let shape = v.shape();
    let mut out = Array::zeros(shape).expect("valid shape");
    let so = c_strides(shape);
    unsafe {
        conj_raw(
            shape,
            (v.ptr, v.layout.strides()),
            (out.as_mut_slice().as_mut_ptr(), &so[..shape.len()]),
        );
    }
    out
}

/// Extracts the real part of a complex array.
pub fn real<T: ComplexFloat>(a: impl AsView<Complex<T>>) -> Array<T> {
    let v = a.as_view();
    let shape = v.shape();
    let mut out = Array::zeros(shape).expect("valid shape");
    let so = c_strides(shape);
    unsafe {
        walk::unary(
            shape,
            (v.ptr, v.layout.strides()),
            (out.as_mut_slice().as_mut_ptr(), &so[..shape.len()]),
            |z| z.re,
        );
    }
    out
}

/// Extracts the imaginary part of a complex array.
pub fn imag<T: ComplexFloat>(a: impl AsView<Complex<T>>) -> Array<T> {
    let v = a.as_view();
    let shape = v.shape();
    let mut out = Array::zeros(shape).expect("valid shape");
    let so = c_strides(shape);
    unsafe {
        walk::unary(
            shape,
            (v.ptr, v.layout.strides()),
            (out.as_mut_slice().as_mut_ptr(), &so[..shape.len()]),
            |z| z.im,
        );
    }
    out
}

/// Computes the counterclockwise angle in `(-pi, pi]` (or degrees if `deg`).
pub fn angle<T: ComplexFloat>(a: impl AsView<Complex<T>>, deg: bool) -> Array<T> {
    let v = a.as_view();
    let shape = v.shape();
    let mut out = Array::zeros(shape).expect("valid shape");
    let so = c_strides(shape);
    unsafe {
        angle_complex_raw(
            shape,
            (v.ptr, v.layout.strides()),
            (out.as_mut_slice().as_mut_ptr(), &so[..shape.len()]),
            deg,
        );
    }
    out
}

/// Returns `true` for each element whose imaginary part is non-zero.
pub fn iscomplex<T: ComplexFloat>(a: impl AsView<Complex<T>>) -> Array<bool> {
    let v = a.as_view();
    let shape = v.shape();
    let mut out = Array::zeros(shape).expect("valid shape");
    let so = c_strides(shape);
    unsafe {
        walk::unary(
            shape,
            (v.ptr, v.layout.strides()),
            (out.as_mut_slice().as_mut_ptr(), &so[..shape.len()]),
            |z| z.im != T::ZERO,
        );
    }
    out
}

/// Returns `true` for each element whose imaginary part is zero.
pub fn isreal<T: ComplexFloat>(a: impl AsView<Complex<T>>) -> Array<bool> {
    let v = a.as_view();
    let shape = v.shape();
    let mut out = Array::zeros(shape).expect("valid shape");
    let so = c_strides(shape);
    unsafe {
        walk::unary(
            shape,
            (v.ptr, v.layout.strides()),
            (out.as_mut_slice().as_mut_ptr(), &so[..shape.len()]),
            |z| z.im == T::ZERO,
        );
    }
    out
}

/// If all imaginary parts have magnitude below `tol` (times `eps` when `tol > 1`), returns the
/// real part; otherwise returns `Err(copy)` of the complex array.
pub fn real_if_close<T: ComplexFloat>(
    a: impl AsView<Complex<T>>,
    tol: f64,
) -> std::result::Result<Array<T>, Array<Complex<T>>> {
    let v = a.as_view();
    let shape = v.shape();
    if unsafe { all_imag_close_raw(shape, (v.ptr, v.layout.strides()), tol) } {
        Ok(real(v))
    } else {
        let mut out = Array::zeros(shape).expect("valid shape");
        let so = c_strides(shape);
        unsafe {
            walk::unary(
                shape,
                (v.ptr, v.layout.strides()),
                (out.as_mut_slice().as_mut_ptr(), &so[..shape.len()]),
                |z| z,
            );
        }
        Err(out)
    }
}

/// Sorts a complex array along its last axis by `(re, im)` with NaNs last.
pub fn sort_complex<T: ComplexFloat>(a: impl AsView<Complex<T>>) -> Result<Array<Complex<T>>> {
    let v = a.as_view();
    let shape = v.shape();
    if shape.is_empty() {
        return Err(Error::AxisOutOfRange { axis: 0, ndim: 0 });
    }
    let mut out = Array::zeros(shape)?;
    let so = c_strides(shape);
    unsafe {
        sort_complex_rows(
            shape,
            shape.len() - 1,
            (v.ptr, v.layout.strides()),
            (out.as_mut_slice().as_mut_ptr(), &so[..shape.len()]),
        );
    }
    Ok(out)
}
