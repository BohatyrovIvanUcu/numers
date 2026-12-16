//! Complex numbers and the FFT on [`DynArray`]s: what `numpy.real`, `imag`, `angle`,
//! `iscomplex`, `isreal`, `real_if_close`, `sort_complex`, `conjugate` and `numpy.fft` do for
//! numers' own arrays.
//!
//! Results are laid out in NumPy's "K" order of the input. Errors mean "not here": the bindings
//! leave those calls to NumPy.

use crate::error::{Error, Result};
use crate::kernels::complex::{
    Complex, all_imag_close_raw, angle_complex_raw, angle_real_raw, conj_raw, iscomplex_raw,
    isreal_raw, sort_complex_rows,
};
use crate::kernels::fft::{
    Norm, fft_1d_c2c_raw, fft_1d_r2c_raw, fftfreq_raw, fftn_c2c_raw, fftn_r2c_raw, fftshift_raw,
    irfft_1d_c2r_raw, irfft_1d_r2r_raw, irfftn_c2r_raw, irfftn_r2r_raw, rfft_1d_raw, rfftfreq_raw,
    rfftn_raw,
};
use crate::kernels::walk::unary;
use crate::ufunc::{alloc_k_order, same, shares};
use crate::{DType, DynArray, Order};

/// Runs `$body` with `$t` the float of the precision of `$d` (single for complex64 and float32).
macro_rules! by_precision {
    ($d:expr, $t:ident => $body:expr) => {
        match $d {
            DType::C64 | DType::F32 => {
                type $t = f32;
                $body
            }
            DType::C128 | DType::F64 => {
                type $t = f64;
                $body
            }
            _ => return Err(Error::InvalidValue),
        }
    };
}

/// The type of the real and imaginary parts of a complex type.
pub fn real_dtype(d: DType) -> Option<DType> {
    match d {
        DType::C64 => Some(DType::F32),
        DType::C128 => Some(DType::F64),
        _ => None,
    }
}

fn is_number(d: DType) -> bool {
    !matches!(d, DType::Opaque { .. })
}

/// A new array of `dtype` and `shape`, laid out as `like` is.
fn new_like(like: &DynArray, dtype: DType, shape: &[usize]) -> Result<DynArray> {
    if shape.len() != like.ndim() {
        return Err(Error::ShapeMismatch);
    }
    alloc_k_order(dtype, shape, &[like.strides()])
}

/// The real (`at = 0`) or imaginary (`at = 1`) parts of complex `a`, as a view.
fn part(a: &DynArray, at: usize) -> Result<DynArray> {
    let real = real_dtype(a.dtype()).ok_or(Error::InvalidValue)?;
    DynArray::new(
        a.storage().clone(),
        a.offset() + at * real.size(),
        real,
        a.shape(),
        a.strides(),
        a.is_writeable(),
    )
}

/// `numpy.real`: a view of the real parts of a complex array, `a` itself for a real one.
pub fn real(a: &DynArray) -> Result<DynArray> {
    match real_dtype(a.dtype()) {
        Some(_) => part(a, 0),
        None if is_number(a.dtype()) => Ok(a.clone()),
        None => Err(Error::InvalidValue),
    }
}

/// `numpy.imag`: a view of the imaginary parts of a complex array, read-only zeros of the
/// same type for a real one.
pub fn imag(a: &DynArray) -> Result<DynArray> {
    match real_dtype(a.dtype()) {
        Some(_) => part(a, 1),
        None if is_number(a.dtype()) => {
            let mut z = new_like(a, a.dtype(), a.shape())?;
            z.set_read_only();
            Ok(z)
        }
        None => Err(Error::InvalidValue),
    }
}

/// `numpy.real_if_close`: the real parts of complex `a` as a view if every imaginary part is
/// below `tol` (machine epsilons when `tol > 1`); `None` when `a` stays as it is.
pub fn real_if_close(a: &DynArray, tol: f64) -> Result<Option<DynArray>> {
    let d = a.dtype();
    if real_dtype(d).is_none() {
        return if is_number(d) {
            Ok(None)
        } else {
            Err(Error::InvalidValue)
        };
    }
    let n = a.ndim();
    let sa = a.element_strides();
    // SAFETY: `a` was checked when made; its elements are `Complex<T>`.
    let close = by_precision!(d, T => unsafe {
        all_imag_close_raw::<T>(a.shape(), (a.as_ptr().cast_const().cast(), &sa[..n]), tol)
    });
    if close {
        part(a, 0).map(Some)
    } else {
        Ok(None)
    }
}

/// `numpy.conjugate` of a complex array, into `out` if given (of the same type and shape).
pub fn conj(a: &DynArray, out: Option<&DynArray>) -> Result<DynArray> {
    let d = a.dtype();
    real_dtype(d).ok_or(Error::InvalidValue)?;
    let out = match out {
        Some(o) => {
            let repeats = a
                .shape()
                .iter()
                .zip(o.strides())
                .any(|(&n, &s)| n > 1 && s == 0);
            if o.dtype() != d || o.shape() != a.shape() || !o.is_writeable() || repeats {
                return Err(Error::InvalidValue);
            }
            o.clone()
        }
        None => new_like(a, d, a.shape())?,
    };
    // An `out` that overlaps `a` in another order would read what it already wrote.
    let src = if shares(a, &out) && !same(a, &out) {
        a.copy(Order::C)
    } else {
        a.clone()
    };
    let n = a.ndim();
    let (sa, so) = (src.element_strides(), out.element_strides());
    // SAFETY: both checked when made, `out` is writeable and does not overlap `src` otherwise.
    by_precision!(d, T => unsafe {
        conj_raw::<T>(
            a.shape(),
            (src.as_ptr().cast_const().cast(), &sa[..n]),
            (out.as_ptr().cast(), &so[..n]),
        )
    });
    Ok(out)
}

/// `numpy.angle(a, deg)`. Integers of 8 bits would give `float16` in NumPy: an error here.
pub fn angle(a: &DynArray, deg: bool) -> Result<DynArray> {
    let d = a.dtype();
    let n = a.ndim();
    if let Some(r) = real_dtype(d) {
        let out = new_like(a, r, a.shape())?;
        let (sa, so) = (a.element_strides(), out.element_strides());
        // SAFETY: both checked when made; `out` is new.
        by_precision!(d, T => unsafe {
            angle_complex_raw::<T>(
                a.shape(),
                (a.as_ptr().cast_const().cast(), &sa[..n]),
                (out.as_ptr().cast(), &so[..n]),
                deg,
            )
        });
        return Ok(out);
    }
    let r = match d {
        DType::I8 | DType::U8 | DType::Opaque { .. } => return Err(Error::InvalidValue),
        DType::I16 | DType::U16 | DType::F32 => DType::F32,
        _ => DType::F64,
    };
    let src = a.astype(r)?;
    let out = new_like(a, r, a.shape())?;
    let (sa, so) = (src.element_strides(), out.element_strides());
    // SAFETY: as above.
    by_precision!(r, T => unsafe {
        angle_real_raw::<T>(
            a.shape(),
            (src.as_ptr().cast_const().cast(), &sa[..n]),
            (out.as_ptr().cast(), &so[..n]),
            deg,
        )
    });
    Ok(out)
}

/// `numpy.iscomplex` (`real = false`) or `numpy.isreal` (`real = true`): whether each imaginary
/// part is non-zero, or zero.
pub fn is_complex_or_real(a: &DynArray, real: bool) -> Result<DynArray> {
    let d = a.dtype();
    if !is_number(d) {
        return Err(Error::InvalidValue);
    }
    let out = new_like(a, DType::Bool, a.shape())?;
    if real_dtype(d).is_none() {
        // SAFETY: `out` is new; its storage holds exactly its elements.
        unsafe { std::ptr::write_bytes(out.storage().as_ptr(), u8::from(real), out.len()) };
        return Ok(out);
    }
    let n = a.ndim();
    let (sa, so) = (a.element_strides(), out.element_strides());
    let (src, dst) = (a.as_ptr().cast_const(), out.as_ptr());
    // SAFETY: both checked when made; `out` is new.
    by_precision!(d, T => unsafe {
        if real {
            isreal_raw::<T>(a.shape(), (src.cast(), &sa[..n]), (dst.cast(), &so[..n]))
        } else {
            iscomplex_raw::<T>(a.shape(), (src.cast(), &sa[..n]), (dst.cast(), &so[..n]))
        }
    });
    Ok(out)
}

/// `numpy.sort_complex`: sorted along the last axis, by real then imaginary part. Real inputs
/// become complex64 for integers of 8 and 16 bits, complex128 otherwise, as in NumPy.
pub fn sort_complex(a: &DynArray) -> Result<DynArray> {
    let d = a.dtype();
    let n = a.ndim();
    if n == 0 || !is_number(d) {
        return Err(Error::InvalidValue);
    }
    let (c, src) = match real_dtype(d) {
        Some(_) => (d, a.clone()),
        None => {
            let c = match d {
                DType::I8 | DType::U8 | DType::I16 | DType::U16 => DType::C64,
                _ => DType::C128,
            };
            (c, a.astype(real_dtype(c).expect("complex"))?)
        }
    };
    let out = new_like(a, c, a.shape())?;
    let so = out.element_strides();
    let ss = src.element_strides();
    let dst = out.as_ptr();
    // SAFETY: all checked when made; `out` is new and the sort reads each row before writing it.
    by_precision!(c, T => unsafe {
        let from = if d == c {
            (src.as_ptr().cast_const().cast::<Complex<T>>(), &ss[..n])
        } else {
            unary::<T, Complex<T>>(
                a.shape(),
                (src.as_ptr().cast_const().cast(), &ss[..n]),
                (dst.cast(), &so[..n]),
                |v| Complex::new(v, 0.0),
            );
            (dst.cast_const().cast::<Complex<T>>(), &so[..n])
        };
        sort_complex_rows::<T>(a.shape(), n - 1, from, (dst.cast(), &so[..n]))
    });
    Ok(out)
}

/// The array the FFT reads: complex as it is, float32 as it is, other reals as float64.
fn fft_input(a: &DynArray) -> Result<DynArray> {
    match a.dtype() {
        DType::C64 | DType::C128 | DType::F32 | DType::F64 => Ok(a.clone()),
        DType::Opaque { .. } => Err(Error::InvalidValue),
        _ => a.astype(DType::F64),
    }
}

/// The complex type of the precision of `d`.
fn complex_of(d: DType) -> DType {
    if matches!(d, DType::F32 | DType::C64) {
        DType::C64
    } else {
        DType::C128
    }
}

/// `numpy.fft.fft` (`inverse = false`) or `ifft` of `n` points along `axis`.
pub fn fft(a: &DynArray, n: usize, axis: usize, inverse: bool, norm: Norm) -> Result<DynArray> {
    if n == 0 || axis >= a.ndim() {
        return Err(Error::InvalidValue);
    }
    let x = fft_input(a)?;
    let mut shape = a.shape().to_vec();
    shape[axis] = n;
    let out = new_like(a, complex_of(x.dtype()), &shape)?;
    let (k, sx, so) = (a.ndim(), x.element_strides(), out.element_strides());
    let (src, dst) = (x.as_ptr().cast_const(), out.as_ptr());
    // SAFETY: all checked when made; `out` is new, of the shape the kernels expect.
    by_precision!(x.dtype(), T => unsafe {
        if real_dtype(x.dtype()).is_some() {
            fft_1d_c2c_raw::<T>(
                x.shape(), src.cast(), &sx[..k], &shape, dst.cast(), &so[..k], axis, n, inverse,
                norm,
            )
        } else {
            fft_1d_r2c_raw::<T>(
                x.shape(), src.cast(), &sx[..k], &shape, dst.cast(), &so[..k], axis, n, inverse,
                norm,
            )
        }
    });
    Ok(out)
}

/// `numpy.fft.rfft`, or `ihfft` when `hermitian`: `n / 2 + 1` points of a real input along `axis`.
pub fn rfft(a: &DynArray, n: usize, axis: usize, norm: Norm, hermitian: bool) -> Result<DynArray> {
    if n == 0 || axis >= a.ndim() || real_dtype(a.dtype()).is_some() {
        return Err(Error::InvalidValue); // NumPy raises a TypeError for complex inputs
    }
    let norm = if hermitian { norm.swap() } else { norm };
    let x = fft_input(a)?;
    let mut shape = a.shape().to_vec();
    shape[axis] = n / 2 + 1;
    let out = new_like(a, complex_of(x.dtype()), &shape)?;
    let (k, sx, so) = (a.ndim(), x.element_strides(), out.element_strides());
    let (src, dst) = (x.as_ptr().cast_const(), out.as_ptr());
    // SAFETY: as in [`fft`].
    by_precision!(x.dtype(), T => unsafe {
        rfft_1d_raw::<T>(
            x.shape(), src.cast(), &sx[..k], &shape, dst.cast(), &so[..k], axis, n, norm,
            hermitian,
        )
    });
    Ok(out)
}

/// `numpy.fft.irfft`, or `hfft` when `hermitian`: `n` real points along `axis`.
pub fn irfft(a: &DynArray, n: usize, axis: usize, norm: Norm, hermitian: bool) -> Result<DynArray> {
    if n == 0 || axis >= a.ndim() || a.shape()[axis] == 0 {
        return Err(Error::InvalidValue);
    }
    let norm = if hermitian { norm.swap() } else { norm };
    let x = fft_input(a)?;
    let mut shape = a.shape().to_vec();
    shape[axis] = n;
    let real = real_dtype(complex_of(x.dtype())).expect("complex");
    let out = new_like(a, real, &shape)?;
    let (k, sx, so) = (a.ndim(), x.element_strides(), out.element_strides());
    let (src, dst) = (x.as_ptr().cast_const(), out.as_ptr());
    // SAFETY: as in [`fft`].
    by_precision!(x.dtype(), T => unsafe {
        if real_dtype(x.dtype()).is_some() {
            irfft_1d_c2r_raw::<T>(
                x.shape(), src.cast(), &sx[..k], &shape, dst.cast(), &so[..k], axis, n, norm,
                hermitian,
            )
        } else {
            irfft_1d_r2r_raw::<T>(
                x.shape(), src.cast(), &sx[..k], &shape, dst.cast(), &so[..k], axis, n, norm,
                hermitian,
            )
        }
    });
    Ok(out)
}

/// Which transform [`fftn`] does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FftKind {
    Fft,
    Ifft,
    Rfft,
    Irfft,
}

/// `numpy.fft.fftn` and its kin over `axes`, with `s[i]` points along `axes[i]` (for `Irfft`,
/// the real length of the last one).
pub fn fftn(
    a: &DynArray,
    s: &[usize],
    axes: &[usize],
    kind: FftKind,
    norm: Norm,
) -> Result<DynArray> {
    let k = axes.len();
    if k == 0 || s.len() != k || s.contains(&0) || axes.iter().any(|&ax| ax >= a.ndim()) {
        return Err(Error::InvalidValue);
    }
    let complex_in = real_dtype(a.dtype()).is_some();
    if kind == FftKind::Rfft && complex_in {
        return Err(Error::InvalidValue);
    }
    if kind == FftKind::Irfft && axes.iter().any(|&ax| a.shape()[ax] == 0) {
        return Err(Error::InvalidValue);
    }
    let x = fft_input(a)?;
    let mut shape = a.shape().to_vec();
    match kind {
        // A repeated axis takes its first length, as in NumPy.
        FftKind::Fft | FftKind::Ifft => {
            axes.iter().zip(s).rev().for_each(|(&ax, &n)| shape[ax] = n)
        }
        FftKind::Rfft => {
            shape[axes[k - 1]] = s[k - 1] / 2 + 1;
            (0..k - 1).rev().for_each(|i| shape[axes[i]] = s[i]);
        }
        FftKind::Irfft => axes.iter().zip(s).for_each(|(&ax, &n)| shape[ax] = n),
    }
    let c = complex_of(x.dtype());
    let dtype = if kind == FftKind::Irfft {
        real_dtype(c).expect("complex")
    } else {
        c
    };
    let out = new_like(a, dtype, &shape)?;
    let (nd, sx, so) = (a.ndim(), x.element_strides(), out.element_strides());
    let (src, dst) = (x.as_ptr().cast_const(), out.as_ptr());
    let inverse = kind == FftKind::Ifft;
    let xs = x.shape();
    let (sx, so) = (&sx[..nd], &so[..nd]);
    // SAFETY: as in [`fft`].
    by_precision!(x.dtype(), T => unsafe {
        match (kind, complex_in) {
            (FftKind::Fft | FftKind::Ifft, true) => fftn_c2c_raw::<T>(
                xs, src.cast(), sx, &shape, dst.cast(), so, axes, s, inverse, norm,
            ),
            (FftKind::Fft | FftKind::Ifft, false) => fftn_r2c_raw::<T>(
                xs, src.cast(), sx, &shape, dst.cast(), so, axes, s, inverse, norm,
            ),
            (FftKind::Rfft, _) => {
                rfftn_raw::<T>(xs, src.cast(), sx, &shape, dst.cast(), so, axes, s, norm)
            }
            (FftKind::Irfft, true) => {
                irfftn_c2r_raw::<T>(xs, src.cast(), sx, &shape, dst.cast(), so, axes, s, norm)
            }
            (FftKind::Irfft, false) => {
                irfftn_r2r_raw::<T>(xs, src.cast(), sx, &shape, dst.cast(), so, axes, s, norm)
            }
        }
    });
    Ok(out)
}

/// `numpy.fft.fftfreq(n, d)`, or `rfftfreq` when `real`.
pub fn fftfreq(n: usize, d: f64, real: bool) -> Result<DynArray> {
    if n == 0 || d == 0.0 {
        return Err(Error::InvalidValue);
    }
    let len = if real { n / 2 + 1 } else { n };
    let out = DynArray::zeros(DType::F64, &[len], Order::C)?;
    let ptr = out.as_ptr().cast();
    // SAFETY: `out` is new and holds `len` contiguous `f64`s.
    unsafe {
        if real {
            rfftfreq_raw(n, d, ptr, 1)
        } else {
            fftfreq_raw(n, d, ptr, 1)
        }
    };
    Ok(out)
}

/// `numpy.fft.fftshift`, or `ifftshift` when `inverse`, over `axes`.
pub fn fftshift(a: &DynArray, axes: &[usize], inverse: bool) -> Result<DynArray> {
    if !is_number(a.dtype()) || axes.iter().any(|&ax| ax >= a.ndim()) {
        return Err(Error::InvalidValue);
    }
    let out = new_like(a, a.dtype(), a.shape())?;
    // SAFETY: both checked when made, with byte strides; `out` is new.
    unsafe {
        fftshift_raw(
            a.shape(),
            axes,
            inverse,
            a.as_ptr(),
            a.strides(),
            out.as_ptr(),
            out.strides(),
            a.dtype().size(),
        )
    };
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn c128(v: &[(f64, f64)], shape: &[usize]) -> DynArray {
        let data: Vec<_> = v.iter().map(|&(re, im)| Complex::new(re, im)).collect();
        DynArray::from_vec(data, shape).unwrap()
    }

    fn parts(a: &DynArray) -> (Vec<f64>, Vec<f64>) {
        (
            real(a).unwrap().to_vec().unwrap(),
            imag(a).unwrap().to_vec().unwrap(),
        )
    }

    #[test]
    fn parts_are_views() {
        let a = c128(&[(1.0, 2.0), (3.0, -4.0)], &[2]);
        assert!(std::sync::Arc::ptr_eq(
            real(&a).unwrap().storage(),
            a.storage()
        ));
        assert_eq!(parts(&a), (vec![1.0, 3.0], vec![2.0, -4.0]));
        let f = DynArray::from_vec(vec![1.0f32, 2.0], &[2]).unwrap();
        let z = imag(&f).unwrap();
        assert_eq!((z.dtype(), z.is_writeable()), (DType::F32, false));
        assert_eq!(z.to_vec::<f32>().unwrap(), [0.0, 0.0]);
    }

    #[test]
    fn close_angle_and_tests() {
        let a = c128(&[(1.0, 1e-20), (2.0, 0.0)], &[2]);
        assert_eq!(
            real_if_close(&a, 100.0).unwrap().unwrap().dtype(),
            DType::F64
        );
        let b = c128(&[(1.0, 1.0)], &[1]);
        assert!(real_if_close(&b, 100.0).unwrap().is_none());
        assert_eq!(angle(&b, true).unwrap().to_vec::<f64>().unwrap(), [45.0]);
        let i = DynArray::from_vec(vec![-1i16, 1], &[2]).unwrap();
        let ai = angle(&i, false).unwrap();
        assert_eq!(ai.to_vec::<f32>().unwrap(), [std::f32::consts::PI, 0.0]);
        assert!(angle(&DynArray::from_vec(vec![1u8], &[1]).unwrap(), false).is_err());
        let m = is_complex_or_real(&a, false).unwrap();
        assert_eq!(m.dtype(), DType::Bool);
        // SAFETY: `m` holds `m.len()` contiguous bytes.
        let bytes =
            |m: &DynArray| unsafe { std::slice::from_raw_parts(m.as_ptr(), m.len()).to_vec() };
        assert_eq!(bytes(&m), [1, 0]);
        assert_eq!(bytes(&is_complex_or_real(&i, true).unwrap()), [1, 1]);
    }

    #[test]
    fn conj_and_sort() {
        let a = c128(&[(2.0, 1.0), (1.0, -1.0), (1.0, -2.0)], &[3]);
        assert_eq!(parts(&conj(&a, None).unwrap()).1, [-1.0, 1.0, 2.0]);
        conj(&a, Some(&a)).unwrap(); // in place
        assert_eq!(parts(&a).1, [-1.0, 1.0, 2.0]);
        let s = sort_complex(&a).unwrap();
        assert_eq!(parts(&s), (vec![1.0, 1.0, 2.0], vec![1.0, 2.0, -1.0]));
        let r = sort_complex(&DynArray::from_vec(vec![3i8, 1, 2], &[3]).unwrap()).unwrap();
        assert_eq!(r.dtype(), DType::C64);
        assert_eq!(real(&r).unwrap().to_vec::<f32>().unwrap(), [1.0, 2.0, 3.0]);
    }

    #[test]
    fn transforms() {
        let x = DynArray::from_vec(vec![1.0f64, 2.0, 3.0, 4.0], &[4]).unwrap();
        let f = fft(&x, 4, 0, false, Norm::Backward).unwrap();
        assert_eq!(f.dtype(), DType::C128);
        let near = |v: Vec<f64>, w: &[f64]| v.iter().zip(w).all(|(a, b)| (a - b).abs() < 1e-12);
        assert!(near(parts(&f).0, &[10.0, -2.0, -2.0, -2.0]));
        let r = rfft(&x, 4, 0, Norm::Backward, false).unwrap();
        assert_eq!(r.shape(), &[3]);
        let back = irfft(&r, 4, 0, Norm::Backward, false)
            .unwrap()
            .to_vec::<f64>()
            .unwrap();
        assert!(near(back, &[1.0, 2.0, 3.0, 4.0]));
        assert!(rfft(&f, 4, 0, Norm::Backward, false).is_err());
        let m = x.reshape(&[2, 2]).unwrap();
        let n2 = fftn(&m, &[2, 2], &[0, 1], FftKind::Fft, Norm::Backward).unwrap();
        assert!(near(parts(&n2).0, &[10.0, -2.0, -4.0, 0.0]));
        let ints = DynArray::from_vec(vec![1i32, 0, 0, 0], &[4]).unwrap();
        assert_eq!(
            fft(&ints, 4, 0, true, Norm::Backward).unwrap().dtype(),
            DType::C128
        );
        let fr = fftfreq(4, 1.0, false).unwrap();
        assert_eq!(fr.to_vec::<f64>().unwrap(), [0.0, 0.25, -0.5, -0.25]);
        assert_eq!(fftfreq(4, 1.0, true).unwrap().len(), 3);
        let sh = fftshift(&x, &[0], false).unwrap();
        assert_eq!(sh.to_vec::<f64>().unwrap(), [3.0, 4.0, 1.0, 2.0]);
        let un = fftshift(&sh, &[0], true).unwrap();
        assert_eq!(un.to_vec::<f64>().unwrap(), [1.0, 2.0, 3.0, 4.0]);
    }
}
