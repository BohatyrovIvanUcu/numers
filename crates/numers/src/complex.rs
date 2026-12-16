//! Complex number operations on unified [`Array`]s (`real`, `imag`, `conj`, `angle`,
//! `real_if_close`, `iscomplex`, `isreal`, `iscomplexobj`, `isrealobj`, `sort_complex`).

#![forbid(unsafe_code)]

use std::cmp::Ordering;

pub use crate::kernels::complex::Complex;
use crate::kernels::complex::{ComplexFloat, cmp_complex};
use crate::kernels::element::{Cast, RawBool};
use crate::{Array, DType, Error, Item, Result, axis_order};

/// Returns the real floating-point dtype corresponding to a complex dtype (`C64 -> F32`, `C128 -> F64`).
pub fn real_dtype(d: DType) -> Option<DType> {
    match d {
        DType::C64 => Some(DType::F32),
        DType::C128 => Some(DType::F64),
        _ => None,
    }
}

/// Returns the complex dtype corresponding to `d` (`F32`/`C64 -> C64`, other numeric -> `C128`).
pub fn complex_dtype(d: DType) -> Option<DType> {
    match d {
        DType::Opaque { .. } => None,
        DType::F32 | DType::C64 => Some(DType::C64),
        _ => Some(DType::C128),
    }
}

/// Allocates a new array of `dtype` and `shape` preserving `like`'s `"K"` axis order even when
/// axis lengths differ from `like` (e.g. padded/cropped FFT axes).
pub(crate) fn alloc_k_order_like(like: &Array, dtype: DType, shape: &[usize]) -> Result<Array> {
    let ndim = shape.len();
    if ndim != like.ndim() {
        return Err(Error::ShapeMismatch);
    }
    if ndim <= 1 || shape.contains(&0) {
        return Array::zeros(dtype, shape, crate::Order::C);
    }
    let order = axis_order(ndim, &[like.strides()])?;
    let mut laid = crate::Dims::filled(ndim, 0)?;
    let mut back = crate::Dims::filled(ndim, 0)?;
    for (i, &ax) in order.iter().enumerate() {
        laid[i] = shape[ax];
        back[ax] = i;
    }
    Array::zeros(dtype, &laid, crate::Order::C)?.permute(&back)
}

/// Converts any real numeric [`Array`] into a fresh K-order array of float type `F` (`f32` or `f64`).
pub(crate) fn cast_real_to_float<F: Item>(a: &Array) -> Result<Array>
where
    RawBool: Cast<F>,
    i8: Cast<F>,
    u8: Cast<F>,
    i16: Cast<F>,
    u16: Cast<F>,
    i32: Cast<F>,
    u32: Cast<F>,
    i64: Cast<F>,
    u64: Cast<F>,
    f32: Cast<F>,
    f64: Cast<F>,
{
    if a.dtype().is_complex() || a.dtype().is_opaque() {
        return Err(Error::CastError {
            from: a.dtype(),
            to: F::DTYPE,
        });
    }
    if a.dtype() == F::DTYPE {
        return Ok(a.clone());
    }
    match a.dtype() {
        DType::Bool => a.map_unary(|x: RawBool| Cast::<F>::cast(x)),
        DType::I8 => a.map_unary(|x: i8| Cast::<F>::cast(x)),
        DType::U8 => a.map_unary(|x: u8| Cast::<F>::cast(x)),
        DType::I16 => a.map_unary(|x: i16| Cast::<F>::cast(x)),
        DType::U16 => a.map_unary(|x: u16| Cast::<F>::cast(x)),
        DType::I32 => a.map_unary(|x: i32| Cast::<F>::cast(x)),
        DType::U32 => a.map_unary(|x: u32| Cast::<F>::cast(x)),
        DType::I64 => a.map_unary(|x: i64| Cast::<F>::cast(x)),
        DType::U64 => a.map_unary(|x: u64| Cast::<F>::cast(x)),
        DType::F32 => a.map_unary(|x: f32| Cast::<F>::cast(x)),
        DType::F64 => a.map_unary(|x: f64| Cast::<F>::cast(x)),
        DType::C64 | DType::C128 | DType::Opaque { .. } => unreachable!(),
    }
}

/// Zero-copy view of the real (`at = 0`) or imaginary (`at = 1`) part of a complex array.
fn complex_part(a: &Array, at: usize) -> Result<Array> {
    let real_dt = real_dtype(a.dtype()).ok_or(Error::InvalidValue)?;
    // On an empty complex array `storage.len()` may be 0, so a non-zero offset would exceed bounds.
    let delta = if a.is_empty() {
        0
    } else {
        (at * real_dt.size()) as isize
    };
    a.view_with_dtype(real_dt, delta, a.shape(), a.strides())
}

/// `numpy.real`: returns a zero-copy view of the real part for complex arrays, or a view/clone for real arrays.
pub fn real(a: &Array) -> Result<Array> {
    if a.dtype().is_opaque() {
        return Err(Error::InvalidValue);
    }
    match real_dtype(a.dtype()) {
        Some(_) => complex_part(a, 0),
        None => Ok(a.clone()),
    }
}

/// `numpy.imag`: returns a zero-copy view of the imaginary part for complex arrays, or read-only zeros for real arrays.
pub fn imag(a: &Array) -> Result<Array> {
    if a.dtype().is_opaque() {
        return Err(Error::InvalidValue);
    }
    match real_dtype(a.dtype()) {
        Some(_) => complex_part(a, 1),
        None => {
            let mut z = Array::alloc_k_order(a.dtype(), a.shape(), &[a])?;
            z.set_read_only();
            Ok(z)
        }
    }
}

/// `numpy.real_if_close`: returns a zero-copy view of the real part when every imaginary part is
/// within `tol` (in units of machine epsilon when `tol > 1`), or `None` otherwise.
pub fn real_if_close(a: &Array, tol: f64) -> Result<Option<Array>> {
    let d = a.dtype();
    if d.is_opaque() {
        return Err(Error::InvalidValue);
    }
    if real_dtype(d).is_none() {
        return Ok(None);
    }
    if a.is_empty() {
        return complex_part(a, 0).map(Some);
    }
    let mut close = true;
    match d {
        DType::C64 => {
            let thresh = if tol > 1.0 {
                f32::EPSILON_F64 * tol
            } else {
                tol
            };
            a.for_each_strided::<Complex<f32>>(|z| {
                if close && f64::from(z.im.abs()).partial_cmp(&thresh) != Some(Ordering::Less) {
                    close = false;
                }
            })?;
        }
        DType::C128 => {
            let thresh = if tol > 1.0 {
                f64::EPSILON_F64 * tol
            } else {
                tol
            };
            a.for_each_strided::<Complex<f64>>(|z| {
                if close && z.im.abs().partial_cmp(&thresh) != Some(Ordering::Less) {
                    close = false;
                }
            })?;
        }
        _ => unreachable!(),
    }
    if close {
        complex_part(a, 0).map(Some)
    } else {
        Ok(None)
    }
}

/// `numpy.conjugate`: complex conjugate for complex arrays, or value copy for real numeric arrays.
pub fn conj(a: &Array, out: Option<&Array>) -> Result<Array> {
    let d = a.dtype();
    if d.is_opaque() {
        return Err(Error::InvalidValue);
    }
    let target = match out {
        Some(o) => {
            if !o.is_writeable() {
                return Err(Error::ReadOnly);
            }
            if o.shape() != a.shape() {
                return Err(Error::ShapeMismatch);
            }
            if o.dtype() != d {
                return Err(Error::IncompatibleDType {
                    expected: d,
                    got: o.dtype(),
                });
            }
            if o.has_internal_overlap() {
                return Err(Error::InvalidValue);
            }
            o.clone()
        }
        None => Array::alloc_k_order(d, a.shape(), &[a])?,
    };
    if a.is_empty() {
        return Ok(target);
    }
    if !d.is_complex() && a.same_layout(&target) {
        return Ok(target);
    }
    macro_rules! map_id {
        ($t:ty) => {
            a.map_unary_into::<$t, $t>(&target, |x| x)?
        };
    }
    match d {
        DType::C64 => a.map_unary_into::<Complex<f32>, Complex<f32>>(&target, Complex::conj)?,
        DType::C128 => a.map_unary_into::<Complex<f64>, Complex<f64>>(&target, Complex::conj)?,
        DType::Bool => map_id!(RawBool),
        DType::I8 => map_id!(i8),
        DType::U8 => map_id!(u8),
        DType::I16 => map_id!(i16),
        DType::U16 => map_id!(u16),
        DType::I32 => map_id!(i32),
        DType::U32 => map_id!(u32),
        DType::I64 => map_id!(i64),
        DType::U64 => map_id!(u64),
        DType::F32 => map_id!(f32),
        DType::F64 => map_id!(f64),
        DType::Opaque { .. } => unreachable!(),
    }
    Ok(target)
}

/// `numpy.angle(a, deg)`: counterclockwise phase angle in `(-pi, pi]` (or degrees when `deg = true`).
pub fn angle(a: &Array, deg: bool) -> Result<Array> {
    let d = a.dtype();
    if d.is_opaque() {
        return Err(Error::InvalidValue);
    }
    match d {
        DType::C64 => a.map_unary(|z: Complex<f32>| {
            let v = z.im.atan2(z.re);
            if deg { v * f32::RAD_TO_DEG } else { v }
        }),
        DType::C128 => a.map_unary(|z: Complex<f64>| {
            let v = z.im.atan2(z.re);
            if deg { v * f64::RAD_TO_DEG } else { v }
        }),
        DType::Bool | DType::I8 | DType::U8 | DType::I16 | DType::U16 | DType::F32 => {
            macro_rules! ang32 {
                ($t:ty) => {
                    a.map_unary(|x: $t| {
                        let re: f32 = Cast::<f32>::cast(x);
                        let v = 0.0_f32.atan2(re);
                        if deg { v * f32::RAD_TO_DEG } else { v }
                    })
                };
            }
            match d {
                DType::Bool => ang32!(RawBool),
                DType::I8 => ang32!(i8),
                DType::U8 => ang32!(u8),
                DType::I16 => ang32!(i16),
                DType::U16 => ang32!(u16),
                DType::F32 => ang32!(f32),
                _ => unreachable!(),
            }
        }
        DType::I32 | DType::U32 | DType::I64 | DType::U64 | DType::F64 => {
            macro_rules! ang64 {
                ($t:ty) => {
                    a.map_unary(|x: $t| {
                        let re: f64 = Cast::<f64>::cast(x);
                        let v = 0.0_f64.atan2(re);
                        if deg { v * f64::RAD_TO_DEG } else { v }
                    })
                };
            }
            match d {
                DType::I32 => ang64!(i32),
                DType::U32 => ang64!(u32),
                DType::I64 => ang64!(i64),
                DType::U64 => ang64!(u64),
                DType::F64 => ang64!(f64),
                _ => unreachable!(),
            }
        }
        DType::Opaque { .. } => unreachable!(),
    }
}

fn is_complex_or_real(a: &Array, want_real: bool) -> Result<Array> {
    let d = a.dtype();
    if d.is_opaque() {
        return Err(Error::InvalidValue);
    }
    match d {
        DType::C64 => a.map_unary(|z: Complex<f32>| RawBool::from((z.im == 0.0) == want_real)),
        DType::C128 => a.map_unary(|z: Complex<f64>| RawBool::from((z.im == 0.0) == want_real)),
        _ => {
            if want_real {
                let b = RawBool::from(true);
                let out = Array::alloc_k_order(DType::Bool, a.shape(), &[a])?;
                out.for_each_strided_mut::<RawBool>(|x| *x = b)?;
                Ok(out)
            } else {
                Array::alloc_k_order(DType::Bool, a.shape(), &[a])
            }
        }
    }
}

/// `numpy.iscomplex`: elementwise boolean array testing `im != 0`.
pub fn iscomplex(a: &Array) -> Result<Array> {
    is_complex_or_real(a, false)
}

/// `numpy.isreal`: elementwise boolean array testing `im == 0`.
pub fn isreal(a: &Array) -> Result<Array> {
    is_complex_or_real(a, true)
}

/// `numpy.iscomplexobj`: returns `true` iff `a` has a complex dtype.
pub fn iscomplexobj(a: &Array) -> bool {
    a.dtype().is_complex()
}

/// `numpy.isrealobj`: returns `true` iff `a` does not have a complex dtype.
pub fn isrealobj(a: &Array) -> bool {
    !a.dtype().is_complex()
}

/// `numpy.sort_complex`: sorts `a` along its last axis by `(re, im)` with NaNs last.
///
/// Output dtype matches NumPy 2.x: `complex64` for `complex64`, `int8`, `uint8`, `int16`,
/// `uint16`; `complex128` for all other numeric types (`bool`, 32/64-bit ints, floats, `complex128`).
pub fn sort_complex(a: &Array) -> Result<Array> {
    let d = a.dtype();
    if d.is_opaque() {
        return Err(Error::InvalidValue);
    }
    if a.ndim() == 0 {
        return Err(Error::AxisOutOfRange { axis: 0, ndim: 0 });
    }
    let out = match d {
        DType::C64 => a.copy_with(crate::CopyOrder::K),
        DType::C128 => a.copy_with(crate::CopyOrder::K),
        DType::I8 => a.map_unary(|x: i8| Complex::new(Cast::<f32>::cast(x), 0.0))?,
        DType::U8 => a.map_unary(|x: u8| Complex::new(Cast::<f32>::cast(x), 0.0))?,
        DType::I16 => a.map_unary(|x: i16| Complex::new(Cast::<f32>::cast(x), 0.0))?,
        DType::U16 => a.map_unary(|x: u16| Complex::new(Cast::<f32>::cast(x), 0.0))?,
        DType::Bool => a.map_unary(|x: RawBool| Complex::new(Cast::<f64>::cast(x), 0.0))?,
        DType::I32 => a.map_unary(|x: i32| Complex::new(Cast::<f64>::cast(x), 0.0))?,
        DType::U32 => a.map_unary(|x: u32| Complex::new(Cast::<f64>::cast(x), 0.0))?,
        DType::I64 => a.map_unary(|x: i64| Complex::new(Cast::<f64>::cast(x), 0.0))?,
        DType::U64 => a.map_unary(|x: u64| Complex::new(Cast::<f64>::cast(x), 0.0))?,
        DType::F32 => a.map_unary(|x: f32| Complex::new(Cast::<f64>::cast(x), 0.0))?,
        DType::F64 => a.map_unary(|x: f64| Complex::new(x, 0.0))?,
        DType::Opaque { .. } => unreachable!(),
    };
    if out.is_empty() {
        return Ok(out);
    }
    match out.dtype() {
        DType::C64 => out.for_each_row_mut::<Complex<f32>>(-1, |_, row| {
            row.sort_unstable_by(cmp_complex);
        })?,
        DType::C128 => out.for_each_row_mut::<Complex<f64>>(-1, |_, row| {
            row.sort_unstable_by(cmp_complex);
        })?,
        _ => unreachable!(),
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Order, Scalar};

    fn c128(v: &[(f64, f64)], shape: &[usize]) -> Array {
        let data: Vec<_> = v.iter().map(|&(re, im)| Complex::new(re, im)).collect();
        Array::from_vec(data, shape).unwrap()
    }

    fn c64(v: &[(f32, f32)], shape: &[usize]) -> Array {
        let data: Vec<_> = v.iter().map(|&(re, im)| Complex::new(re, im)).collect();
        Array::from_vec(data, shape).unwrap()
    }

    #[test]
    fn real_and_imag_views_and_empty() {
        let a = c128(&[(1.0, 2.0), (3.0, -4.0)], &[2]);
        let r = real(&a).unwrap();
        let i = imag(&a).unwrap();
        assert!(r.shares_storage(&a));
        assert!(i.shares_storage(&a));
        assert_eq!(r.to_vec::<f64>().unwrap(), [1.0, 3.0]);
        assert_eq!(i.to_vec::<f64>().unwrap(), [2.0, -4.0]);

        // Mutating through view updates original complex array.
        i.set_scalar(&[0], Scalar::F64(99.0)).unwrap();
        assert_eq!(a.to_vec::<Complex<f64>>().unwrap()[0].im, 99.0);

        // Real input -> real shares storage, imag is read-only zeros preserving K-order.
        let f = Array::zeros(DType::F32, &[2, 3], Order::F).unwrap();
        f.set_scalar(&[1, 2], Scalar::F32(5.5)).unwrap();
        assert!(real(&f).unwrap().shares_storage(&f));
        let zi = imag(&f).unwrap();
        assert_eq!(zi.dtype(), DType::F32);
        assert!(!zi.is_writeable());
        assert!(zi.is_f_contiguous());
        assert_eq!(
            zi.set_scalar(&[0, 0], Scalar::F32(1.0)),
            Err(Error::ReadOnly)
        );

        // 0-length complex array must not fail offset bounds check on `imag`.
        let empty = Array::zeros(DType::C128, &[2, 0], Order::C).unwrap();
        let empty_im = imag(&empty).unwrap();
        assert_eq!(
            (empty_im.dtype(), empty_im.shape()),
            (DType::F64, &[2, 0][..])
        );
        assert!(empty_im.shares_storage(&empty));
    }

    #[test]
    fn real_if_close_and_predicates() {
        let close = c64(&[(1.0, 1e-7), (2.0, -1e-7)], &[2]);
        let view = real_if_close(&close, 100.0).unwrap().unwrap();
        assert_eq!(view.dtype(), DType::F32);
        assert!(view.shares_storage(&close));

        let far = c128(&[(1.0, 1.0), (2.0, 0.0)], &[2]);
        assert!(real_if_close(&far, 100.0).unwrap().is_none());

        let with_nan = c128(&[(1.0, f64::NAN)], &[1]);
        assert!(real_if_close(&with_nan, 100.0).unwrap().is_none());

        let real_arr = Array::from_vec(vec![1i32, 2], &[2]).unwrap();
        assert!(real_if_close(&real_arr, 100.0).unwrap().is_none());

        let mixed = c128(&[(1.0, 0.0), (2.0, 1e-9), (3.0, f64::NAN)], &[3]);
        assert_eq!(
            iscomplex(&mixed)
                .unwrap()
                .to_vec::<RawBool>()
                .unwrap()
                .into_iter()
                .map(bool::from)
                .collect::<Vec<_>>(),
            [false, true, true]
        );
        assert_eq!(
            isreal(&mixed)
                .unwrap()
                .to_vec::<RawBool>()
                .unwrap()
                .into_iter()
                .map(bool::from)
                .collect::<Vec<_>>(),
            [true, false, false]
        );
        assert_eq!(
            isreal(&real_arr)
                .unwrap()
                .to_vec::<RawBool>()
                .unwrap()
                .into_iter()
                .map(bool::from)
                .collect::<Vec<_>>(),
            [true, true]
        );
        assert!(iscomplexobj(&mixed) && !isrealobj(&mixed));
        assert!(!iscomplexobj(&real_arr) && isrealobj(&real_arr));
    }

    #[test]
    fn conj_complex_real_overlap_and_errors() {
        let a = c128(&[(1.0, 2.0), (3.0, -4.0), (5.0, 6.0), (7.0, -8.0)], &[2, 2]);
        let c = conj(&a, None).unwrap();
        assert_eq!(
            c.to_vec::<Complex<f64>>().unwrap(),
            [
                Complex::new(1.0, -2.0),
                Complex::new(3.0, 4.0),
                Complex::new(5.0, -6.0),
                Complex::new(7.0, 8.0),
            ]
        );

        // Overlapping transposed out must not corrupt read-before-write.
        let at = a.t();
        conj(&a, Some(&at)).unwrap();
        assert_eq!(
            a.to_vec::<Complex<f64>>().unwrap(),
            [
                Complex::new(1.0, -2.0),
                Complex::new(5.0, -6.0),
                Complex::new(3.0, 4.0),
                Complex::new(7.0, 8.0),
            ]
        );

        // Real inputs work on all numeric dtypes.
        let ri = Array::from_vec(vec![1i32, -2, 3], &[3]).unwrap();
        assert_eq!(
            conj(&ri, None).unwrap().to_vec::<i32>().unwrap(),
            [1, -2, 3]
        );
        conj(&ri, Some(&ri)).unwrap();

        // Semantic errors on `out`.
        let mut ro = Array::zeros(DType::C128, &[2, 2], Order::C).unwrap();
        ro.set_read_only();
        assert_eq!(conj(&a, Some(&ro)).unwrap_err(), Error::ReadOnly);
        let bad_shape = Array::zeros(DType::C128, &[4], Order::C).unwrap();
        assert_eq!(
            conj(&a, Some(&bad_shape)).unwrap_err(),
            Error::ShapeMismatch
        );
        let bad_dt = Array::zeros(DType::C64, &[2, 2], Order::C).unwrap();
        assert_eq!(
            conj(&a, Some(&bad_dt)).unwrap_err(),
            Error::IncompatibleDType {
                expected: DType::C128,
                got: DType::C64
            }
        );
    }

    #[test]
    fn angle_all_dtypes_and_signs() {
        let z = c128(&[(1.0, 1.0), (-0.0, 0.0), (-1.0, -0.0)], &[3]);
        let degs = angle(&z, true).unwrap().to_vec::<f64>().unwrap();
        assert!((degs[0] - 45.0).abs() < 1e-12);
        assert!((degs[1] - 180.0).abs() < 1e-12);
        assert!((degs[2] + 180.0).abs() < 1e-12);

        let u = Array::from_vec(vec![0u8, 2], &[2]).unwrap();
        let au = angle(&u, false).unwrap();
        assert_eq!(au.dtype(), DType::F32);
        assert_eq!(au.to_vec::<f32>().unwrap(), [0.0, 0.0]);

        let i8a = Array::from_vec(vec![-3i8, 5], &[2]).unwrap();
        let ai8 = angle(&i8a, false).unwrap();
        assert_eq!(ai8.dtype(), DType::F32);
        assert!((ai8.to_vec::<f32>().unwrap()[0] - std::f32::consts::PI).abs() < 1e-6);

        let b = Array::from_vec(vec![RawBool::from(true), RawBool::from(false)], &[2]).unwrap();
        let ab = angle(&b, false).unwrap();
        assert_eq!(ab.dtype(), DType::F32);
        assert_eq!(ab.to_vec::<f32>().unwrap(), [0.0, 0.0]);
    }

    #[test]
    fn sort_complex_strided_f_order_nan_and_10d() {
        let f_in = Array::from_vec(
            vec![
                Complex::new(2.0f64, 0.0),
                Complex::new(1.0, f64::NAN),
                Complex::new(1.0, 2.0),
                Complex::new(1.0, -2.0),
                Complex::new(f64::NAN, 1.0),
                Complex::new(-0.0, 0.0),
            ],
            &[2, 3],
        )
        .unwrap()
        .copy(Order::F);
        let sorted = sort_complex(&f_in).unwrap();
        assert!(sorted.is_f_contiguous());
        let v = sorted.to_vec::<Complex<f64>>().unwrap();
        assert_eq!(v[0], Complex::new(1.0, 2.0));
        assert_eq!(v[1], Complex::new(2.0, 0.0));
        assert_eq!(v[2].re, 1.0);
        assert!(v[2].im.is_nan());
        assert_eq!(v[3], Complex::new(-0.0, 0.0));
        assert_eq!(v[4], Complex::new(1.0, -2.0));
        assert!(v[5].re.is_nan());

        // Dtype table matching NumPy 2.x
        let f32a = Array::from_vec(vec![3.0f32, 1.0], &[2]).unwrap();
        assert_eq!(sort_complex(&f32a).unwrap().dtype(), DType::C128);
        let i16a = Array::from_vec(vec![3i16, 1], &[2]).unwrap();
        assert_eq!(sort_complex(&i16a).unwrap().dtype(), DType::C64);
        let ba = Array::from_vec(vec![RawBool::from(true), RawBool::from(false)], &[2]).unwrap();
        assert_eq!(sort_complex(&ba).unwrap().dtype(), DType::C128);

        // 10D support
        let d10 = Array::ones(DType::C64, &[1, 2, 1, 1, 1, 1, 1, 1, 1, 3], Order::C).unwrap();
        assert_eq!(sort_complex(&d10).unwrap().ndim(), 10);

        // 0D and Opaque errors
        let z0 = Array::from_scalar(Scalar::F64(1.0)).unwrap();
        assert!(sort_complex(&z0).is_err());
        let op = Array::zeros(DType::opaque(8, 8).unwrap(), &[2], Order::C).unwrap();
        assert_eq!(real(&op).unwrap_err(), Error::InvalidValue);
        assert_eq!(conj(&op, None).unwrap_err(), Error::InvalidValue);
    }
}
