//! Pure-Rust Discrete Fourier Transforms, frequency grids, and spectrum shifts on [`Array`].
//!
//! Implements all 18 `numpy.fft` functions (`fft`, `ifft`, `fft2`, `ifft2`, `fftn`, `ifftn`,
//! `rfft`, `irfft`, `rfft2`, `irfft2`, `rfftn`, `irfftn`, `hfft`, `ihfft`, `fftfreq`, `rfftfreq`,
//! `fftshift`, `ifftshift`).

use crate::complex::{Complex, alloc_k_order_like, cast_real_to_float, complex_dtype, real_dtype};
pub use crate::kernels::fft::Norm;
use crate::kernels::fft::{
    fft_1d_c2c_raw, fft_1d_r2c_raw, fftfreq_raw, fftn_c2c_raw, fftn_r2c_raw, fftshift_raw,
    irfft_1d_c2r_raw, irfft_1d_r2r_raw, irfftn_c2r_raw, irfftn_r2r_raw, rfft_1d_raw, rfftfreq_raw,
    rfftn_raw,
};
use crate::{Array, CopyOrder, DType, Error, Order, Result, resolve_axis};

/// Options for 1-D FFT functions (`n`, `axis`, `norm`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FftOptions {
    pub n: Option<usize>,
    pub axis: isize,
    pub norm: Norm,
}

impl Default for FftOptions {
    fn default() -> Self {
        Self {
            n: None,
            axis: -1,
            norm: Norm::Backward,
        }
    }
}

/// Options for 2-D and N-D FFT functions (`s`, `axes`, `norm`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FftnOptions<'a> {
    pub s: Option<&'a [usize]>,
    pub axes: Option<&'a [isize]>,
    pub norm: Norm,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FftKind {
    Fft,
    Ifft,
    Rfft,
    Irfft,
}

/// Normalizes FFT inputs: keeps `C64`, `C128`, `F32`, `F64`; promotes other numeric types to `F64`.
fn fft_input(a: &Array) -> Result<Array> {
    match a.dtype() {
        DType::C64 | DType::C128 | DType::F32 | DType::F64 => Ok(a.clone()),
        DType::Opaque { .. } => Err(Error::InvalidValue),
        _ => cast_real_to_float::<f64>(a),
    }
}

fn resolve_nd_axes_and_s(
    in_shape: &[usize],
    s: Option<&[usize]>,
    axes: Option<&[isize]>,
    is_2d: bool,
    invreal: bool,
) -> Result<(Vec<usize>, Vec<usize>)> {
    let ndim = in_shape.len();
    let axes_resolved: Vec<usize> = match axes {
        Some(ax_list) => ax_list
            .iter()
            .map(|&ax| resolve_axis(ax, ndim))
            .collect::<Result<Vec<_>>>()?,
        None => match s {
            Some(s_list) => {
                if s_list.len() > ndim {
                    return Err(Error::ShapeMismatch);
                }
                (ndim - s_list.len()..ndim).collect()
            }
            None if is_2d => vec![resolve_axis(-2, ndim)?, resolve_axis(-1, ndim)?],
            None => (0..ndim).collect(),
        },
    };
    let mut s_resolved: Vec<usize> = match s {
        Some(s_list) => {
            if s_list.len() != axes_resolved.len() {
                return Err(Error::ShapeMismatch);
            }
            s_list.to_vec()
        }
        None => axes_resolved.iter().map(|&ax| in_shape[ax]).collect(),
    };
    if invreal
        && s.is_none()
        && let Some(last) = s_resolved.last_mut()
    {
        *last = last.saturating_sub(1) * 2;
    }
    if s_resolved.contains(&0) {
        return Err(Error::InvalidValue);
    }
    Ok((s_resolved, axes_resolved))
}

fn fft_1d_impl(
    a: &Array,
    n: Option<usize>,
    axis: isize,
    inverse: bool,
    norm: Norm,
) -> Result<Array> {
    if a.dtype().is_opaque() {
        return Err(Error::InvalidValue);
    }
    let ax = resolve_axis(axis, a.ndim())?;
    let n = n.unwrap_or(a.shape()[ax]);
    if n == 0 {
        return Err(Error::InvalidValue);
    }
    let x = fft_input(a)?;
    let mut out_shape = a.shape().to_vec();
    out_shape[ax] = n;
    let out_dt = complex_dtype(x.dtype()).expect("fft_input produces float/complex");
    let out = alloc_k_order_like(a, out_dt, &out_shape)?;
    if out.is_empty() || a.is_empty() {
        return Ok(out);
    }
    let (k, sx, so) = (a.ndim(), x.element_strides(), out.element_strides());
    let (src, dst) = (x.as_ptr().cast_const(), out.as_ptr());
    let is_complex = x.dtype().is_complex();
    match (x.dtype(), is_complex) {
        // SAFETY: `x` and `out` have validated shapes, strides, and disjoint storage.
        (DType::C64, true) => unsafe {
            fft_1d_c2c_raw::<f32>(
                x.shape(),
                src.cast(),
                &sx[..k],
                &out_shape,
                dst.cast(),
                &so[..k],
                ax,
                n,
                inverse,
                norm,
            );
        },
        // SAFETY: as above.
        (DType::C128, true) => unsafe {
            fft_1d_c2c_raw::<f64>(
                x.shape(),
                src.cast(),
                &sx[..k],
                &out_shape,
                dst.cast(),
                &so[..k],
                ax,
                n,
                inverse,
                norm,
            );
        },
        // SAFETY: as above.
        (DType::F32, false) => unsafe {
            fft_1d_r2c_raw::<f32>(
                x.shape(),
                src.cast(),
                &sx[..k],
                &out_shape,
                dst.cast(),
                &so[..k],
                ax,
                n,
                inverse,
                norm,
            );
        },
        // SAFETY: as above.
        (DType::F64, false) => unsafe {
            fft_1d_r2c_raw::<f64>(
                x.shape(),
                src.cast(),
                &sx[..k],
                &out_shape,
                dst.cast(),
                &so[..k],
                ax,
                n,
                inverse,
                norm,
            );
        },
        _ => unreachable!(),
    }
    Ok(out)
}

fn rfft_1d_impl(
    a: &Array,
    n: Option<usize>,
    axis: isize,
    norm: Norm,
    hermitian: bool,
) -> Result<Array> {
    if a.dtype().is_opaque() || a.dtype().is_complex() {
        return Err(Error::InvalidValue);
    }
    let ax = resolve_axis(axis, a.ndim())?;
    let n = n.unwrap_or(a.shape()[ax]);
    if n == 0 {
        return Err(Error::InvalidValue);
    }
    let norm = if hermitian { norm.swap() } else { norm };
    let x = fft_input(a)?;
    let mut out_shape = a.shape().to_vec();
    out_shape[ax] = n / 2 + 1;
    let out_dt = complex_dtype(x.dtype()).expect("fft_input produces float");
    let out = alloc_k_order_like(a, out_dt, &out_shape)?;
    if out.is_empty() || a.is_empty() {
        return Ok(out);
    }
    let (k, sx, so) = (a.ndim(), x.element_strides(), out.element_strides());
    let (src, dst) = (x.as_ptr().cast_const(), out.as_ptr());
    match x.dtype() {
        // SAFETY: `x` and `out` have validated shapes, strides, and disjoint storage.
        DType::F32 => unsafe {
            rfft_1d_raw::<f32>(
                x.shape(),
                src.cast(),
                &sx[..k],
                &out_shape,
                dst.cast(),
                &so[..k],
                ax,
                n,
                norm,
                hermitian,
            );
        },
        // SAFETY: as above.
        DType::F64 => unsafe {
            rfft_1d_raw::<f64>(
                x.shape(),
                src.cast(),
                &sx[..k],
                &out_shape,
                dst.cast(),
                &so[..k],
                ax,
                n,
                norm,
                hermitian,
            );
        },
        _ => unreachable!(),
    }
    Ok(out)
}

fn irfft_1d_impl(
    a: &Array,
    n: Option<usize>,
    axis: isize,
    norm: Norm,
    hermitian: bool,
) -> Result<Array> {
    if a.dtype().is_opaque() {
        return Err(Error::InvalidValue);
    }
    let ax = resolve_axis(axis, a.ndim())?;
    if a.shape()[ax] == 0 {
        return Err(Error::InvalidValue);
    }
    let n = n.unwrap_or_else(|| a.shape()[ax].saturating_sub(1) * 2);
    if n == 0 {
        return Err(Error::InvalidValue);
    }
    let norm = if hermitian { norm.swap() } else { norm };
    let x = fft_input(a)?;
    let mut out_shape = a.shape().to_vec();
    out_shape[ax] = n;
    let c_dt = complex_dtype(x.dtype()).expect("fft_input produces float/complex");
    let out_dt = real_dtype(c_dt).expect("complex");
    let out = alloc_k_order_like(a, out_dt, &out_shape)?;
    if out.is_empty() || a.is_empty() {
        return Ok(out);
    }
    let (k, sx, so) = (a.ndim(), x.element_strides(), out.element_strides());
    let (src, dst) = (x.as_ptr().cast_const(), out.as_ptr());
    match x.dtype() {
        // SAFETY: `x` and `out` have validated shapes, strides, and disjoint storage.
        DType::C64 => unsafe {
            irfft_1d_c2r_raw::<f32>(
                x.shape(),
                src.cast(),
                &sx[..k],
                &out_shape,
                dst.cast(),
                &so[..k],
                ax,
                n,
                norm,
                hermitian,
            );
        },
        // SAFETY: as above.
        DType::C128 => unsafe {
            irfft_1d_c2r_raw::<f64>(
                x.shape(),
                src.cast(),
                &sx[..k],
                &out_shape,
                dst.cast(),
                &so[..k],
                ax,
                n,
                norm,
                hermitian,
            );
        },
        // SAFETY: as above.
        DType::F32 => unsafe {
            irfft_1d_r2r_raw::<f32>(
                x.shape(),
                src.cast(),
                &sx[..k],
                &out_shape,
                dst.cast(),
                &so[..k],
                ax,
                n,
                norm,
                hermitian,
            );
        },
        // SAFETY: as above.
        DType::F64 => unsafe {
            irfft_1d_r2r_raw::<f64>(
                x.shape(),
                src.cast(),
                &sx[..k],
                &out_shape,
                dst.cast(),
                &so[..k],
                ax,
                n,
                norm,
                hermitian,
            );
        },
        _ => unreachable!(),
    }
    Ok(out)
}

fn fftn_impl(
    a: &Array,
    s: Option<&[usize]>,
    axes: Option<&[isize]>,
    is_2d: bool,
    kind: FftKind,
    norm: Norm,
) -> Result<Array> {
    if a.dtype().is_opaque() {
        return Err(Error::InvalidValue);
    }
    let complex_in = a.dtype().is_complex();
    if kind == FftKind::Rfft && complex_in {
        return Err(Error::InvalidValue);
    }
    let invreal = kind == FftKind::Irfft;
    let (s_res, axes_res) = resolve_nd_axes_and_s(a.shape(), s, axes, is_2d, invreal)?;
    if axes_res.is_empty() {
        return match kind {
            FftKind::Fft | FftKind::Ifft => Ok(fft_input(a)?.copy_with(CopyOrder::K)),
            FftKind::Rfft | FftKind::Irfft => Err(Error::InvalidValue),
        };
    }
    if kind == FftKind::Irfft && axes_res.iter().any(|&ax| a.shape()[ax] == 0) {
        return Err(Error::InvalidValue);
    }

    let x = fft_input(a)?;
    let mut out_shape = a.shape().to_vec();
    let k = axes_res.len();
    match kind {
        FftKind::Fft | FftKind::Ifft => {
            axes_res
                .iter()
                .zip(&s_res)
                .rev()
                .for_each(|(&ax, &n)| out_shape[ax] = n);
        }
        FftKind::Rfft => {
            out_shape[axes_res[k - 1]] = s_res[k - 1] / 2 + 1;
            (0..k - 1)
                .rev()
                .for_each(|i| out_shape[axes_res[i]] = s_res[i]);
        }
        FftKind::Irfft => {
            axes_res
                .iter()
                .zip(&s_res)
                .for_each(|(&ax, &n)| out_shape[ax] = n);
        }
    }

    let c_dt = complex_dtype(x.dtype()).expect("fft_input produces float/complex");
    let out = if kind == FftKind::Irfft {
        alloc_k_order_like(a, real_dtype(c_dt).expect("complex"), &out_shape)?
    } else {
        alloc_k_order_like(a, c_dt, &out_shape)?
    };
    if out.is_empty() || a.is_empty() {
        return Ok(out);
    }

    let (nd, sx, so) = (a.ndim(), x.element_strides(), out.element_strides());
    let (src, dst) = (x.as_ptr().cast_const(), out.as_ptr());
    let inverse = kind == FftKind::Ifft;
    let xs = x.shape();
    let (sx, so) = (&sx[..nd], &so[..nd]);

    match (kind, x.dtype()) {
        // SAFETY: `x` and `out` have validated shapes, strides, non-zero `s_res`, and disjoint storage.
        (FftKind::Fft | FftKind::Ifft, DType::C64) => unsafe {
            fftn_c2c_raw::<f32>(
                xs,
                src.cast(),
                sx,
                &out_shape,
                dst.cast(),
                so,
                &axes_res,
                &s_res,
                inverse,
                norm,
            );
        },
        // SAFETY: as above.
        (FftKind::Fft | FftKind::Ifft, DType::C128) => unsafe {
            fftn_c2c_raw::<f64>(
                xs,
                src.cast(),
                sx,
                &out_shape,
                dst.cast(),
                so,
                &axes_res,
                &s_res,
                inverse,
                norm,
            );
        },
        // SAFETY: as above.
        (FftKind::Fft | FftKind::Ifft, DType::F32) => unsafe {
            fftn_r2c_raw::<f32>(
                xs,
                src.cast(),
                sx,
                &out_shape,
                dst.cast(),
                so,
                &axes_res,
                &s_res,
                inverse,
                norm,
            );
        },
        // SAFETY: as above.
        (FftKind::Fft | FftKind::Ifft, DType::F64) => unsafe {
            fftn_r2c_raw::<f64>(
                xs,
                src.cast(),
                sx,
                &out_shape,
                dst.cast(),
                so,
                &axes_res,
                &s_res,
                inverse,
                norm,
            );
        },
        // SAFETY: as above.
        (FftKind::Rfft, DType::F32) => unsafe {
            rfftn_raw::<f32>(
                xs,
                src.cast(),
                sx,
                &out_shape,
                dst.cast(),
                so,
                &axes_res,
                &s_res,
                norm,
            );
        },
        // SAFETY: as above.
        (FftKind::Rfft, DType::F64) => unsafe {
            rfftn_raw::<f64>(
                xs,
                src.cast(),
                sx,
                &out_shape,
                dst.cast(),
                so,
                &axes_res,
                &s_res,
                norm,
            );
        },
        // SAFETY: as above.
        (FftKind::Irfft, DType::C64) => unsafe {
            irfftn_c2r_raw::<f32>(
                xs,
                src.cast(),
                sx,
                &out_shape,
                dst.cast(),
                so,
                &axes_res,
                &s_res,
                norm,
            );
        },
        // SAFETY: as above.
        (FftKind::Irfft, DType::C128) => unsafe {
            irfftn_c2r_raw::<f64>(
                xs,
                src.cast(),
                sx,
                &out_shape,
                dst.cast(),
                so,
                &axes_res,
                &s_res,
                norm,
            );
        },
        // SAFETY: as above.
        (FftKind::Irfft, DType::F32) => unsafe {
            irfftn_r2r_raw::<f32>(
                xs,
                src.cast(),
                sx,
                &out_shape,
                dst.cast(),
                so,
                &axes_res,
                &s_res,
                norm,
            );
        },
        // SAFETY: as above.
        (FftKind::Irfft, DType::F64) => unsafe {
            irfftn_r2r_raw::<f64>(
                xs,
                src.cast(),
                sx,
                &out_shape,
                dst.cast(),
                so,
                &axes_res,
                &s_res,
                norm,
            );
        },
        _ => unreachable!(),
    }
    let _ = size_of_complex_check::<f32>;
    Ok(out)
}

const fn size_of_complex_check<T>() -> usize {
    std::mem::size_of::<Complex<T>>()
}

/// `numpy.fft.fft`: 1-D discrete Fourier transform.
pub fn fft(a: &Array, n: Option<usize>, axis: isize, norm: Norm) -> Result<Array> {
    fft_1d_impl(a, n, axis, false, norm)
}

/// `numpy.fft.ifft`: 1-D inverse discrete Fourier transform.
pub fn ifft(a: &Array, n: Option<usize>, axis: isize, norm: Norm) -> Result<Array> {
    fft_1d_impl(a, n, axis, true, norm)
}

/// `numpy.fft.rfft`: 1-D discrete Fourier transform of a real array.
pub fn rfft(a: &Array, n: Option<usize>, axis: isize, norm: Norm) -> Result<Array> {
    rfft_1d_impl(a, n, axis, norm, false)
}

/// `numpy.fft.irfft`: 1-D inverse discrete Fourier transform of a real signal.
pub fn irfft(a: &Array, n: Option<usize>, axis: isize, norm: Norm) -> Result<Array> {
    irfft_1d_impl(a, n, axis, norm, false)
}

/// `numpy.fft.hfft`: 1-D FFT of a signal with Hermitian symmetry, returning real output.
pub fn hfft(a: &Array, n: Option<usize>, axis: isize, norm: Norm) -> Result<Array> {
    irfft_1d_impl(a, n, axis, norm, true)
}

/// `numpy.fft.ihfft`: 1-D inverse FFT of a real signal, returning Hermitian-symmetric spectrum.
pub fn ihfft(a: &Array, n: Option<usize>, axis: isize, norm: Norm) -> Result<Array> {
    rfft_1d_impl(a, n, axis, norm, true)
}

/// `numpy.fft.fft2`: 2-D discrete Fourier transform.
pub fn fft2(a: &Array, s: Option<&[usize]>, axes: Option<&[isize]>, norm: Norm) -> Result<Array> {
    fftn_impl(a, s, axes, true, FftKind::Fft, norm)
}

/// `numpy.fft.ifft2`: 2-D inverse discrete Fourier transform.
pub fn ifft2(a: &Array, s: Option<&[usize]>, axes: Option<&[isize]>, norm: Norm) -> Result<Array> {
    fftn_impl(a, s, axes, true, FftKind::Ifft, norm)
}

/// `numpy.fft.rfft2`: 2-D discrete Fourier transform of a real array.
pub fn rfft2(a: &Array, s: Option<&[usize]>, axes: Option<&[isize]>, norm: Norm) -> Result<Array> {
    fftn_impl(a, s, axes, true, FftKind::Rfft, norm)
}

/// `numpy.fft.irfft2`: 2-D inverse discrete Fourier transform of a real signal.
pub fn irfft2(a: &Array, s: Option<&[usize]>, axes: Option<&[isize]>, norm: Norm) -> Result<Array> {
    fftn_impl(a, s, axes, true, FftKind::Irfft, norm)
}

/// `numpy.fft.fftn`: N-D discrete Fourier transform.
pub fn fftn(a: &Array, s: Option<&[usize]>, axes: Option<&[isize]>, norm: Norm) -> Result<Array> {
    fftn_impl(a, s, axes, false, FftKind::Fft, norm)
}

/// `numpy.fft.ifftn`: N-D inverse discrete Fourier transform.
pub fn ifftn(a: &Array, s: Option<&[usize]>, axes: Option<&[isize]>, norm: Norm) -> Result<Array> {
    fftn_impl(a, s, axes, false, FftKind::Ifft, norm)
}

/// `numpy.fft.rfftn`: N-D discrete Fourier transform of a real array.
pub fn rfftn(a: &Array, s: Option<&[usize]>, axes: Option<&[isize]>, norm: Norm) -> Result<Array> {
    fftn_impl(a, s, axes, false, FftKind::Rfft, norm)
}

/// `numpy.fft.irfftn`: N-D inverse discrete Fourier transform of a real signal.
pub fn irfftn(a: &Array, s: Option<&[usize]>, axes: Option<&[isize]>, norm: Norm) -> Result<Array> {
    fftn_impl(a, s, axes, false, FftKind::Irfft, norm)
}

/// `numpy.fft.fftfreq(n, d)`: Discrete Fourier Transform sample frequencies.
pub fn fftfreq(n: usize, d: f64) -> Result<Array> {
    if n == 0 || !d.is_finite() || d == 0.0 {
        return Err(Error::InvalidValue);
    }
    let out = Array::zeros(DType::F64, &[n], Order::C)?;
    // SAFETY: `out` is a freshly allocated contiguous `F64` array of length `n`.
    unsafe { fftfreq_raw(n, d, out.as_ptr().cast(), 1) };
    Ok(out)
}

/// `numpy.fft.rfftfreq(n, d)`: Discrete Fourier Transform sample frequencies for `rfft`.
pub fn rfftfreq(n: usize, d: f64) -> Result<Array> {
    if n == 0 || !d.is_finite() || d == 0.0 {
        return Err(Error::InvalidValue);
    }
    let len = n / 2 + 1;
    let out = Array::zeros(DType::F64, &[len], Order::C)?;
    // SAFETY: `out` is a freshly allocated contiguous `F64` array of length `len`.
    unsafe { rfftfreq_raw(n, d, out.as_ptr().cast(), 1) };
    Ok(out)
}

fn shift_impl(a: &Array, axes: Option<&[isize]>, inverse: bool) -> Result<Array> {
    if a.dtype().is_opaque() {
        return Err(Error::InvalidValue);
    }
    let ndim = a.ndim();
    let resolved_axes: Vec<usize> = match axes {
        Some(ax_list) => ax_list
            .iter()
            .map(|&ax| resolve_axis(ax, ndim))
            .collect::<Result<Vec<_>>>()?,
        None => (0..ndim).collect(),
    };
    if a.is_empty() {
        return Array::alloc_k_order(a.dtype(), a.shape(), &[a]);
    }
    if ndim == 0 || resolved_axes.is_empty() {
        return Ok(a.copy_with(CopyOrder::K));
    }
    let out = Array::alloc_k_order(a.dtype(), a.shape(), &[a])?;
    // SAFETY: `a` and `out` have validated shapes, byte strides, element size, and disjoint storage.
    unsafe {
        fftshift_raw(
            a.shape(),
            &resolved_axes,
            inverse,
            a.as_ptr(),
            a.strides(),
            out.as_ptr(),
            out.strides(),
            a.dtype().size(),
        );
    }
    Ok(out)
}

/// `numpy.fft.fftshift`: shifts the zero-frequency component to the center of the spectrum.
pub fn fftshift(a: &Array, axes: Option<&[isize]>) -> Result<Array> {
    shift_impl(a, axes, false)
}

/// `numpy.fft.ifftshift`: inverse of [`fftshift`].
pub fn ifftshift(a: &Array, axes: Option<&[isize]>) -> Result<Array> {
    shift_impl(a, axes, true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Scalar;
    use crate::complex::{imag, real};

    fn approx_eq(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol
    }

    fn approx_c(a: Complex<f64>, b: Complex<f64>, tol: f64) -> bool {
        approx_eq(a.re, b.re, tol) && approx_eq(a.im, b.im, tol)
    }

    #[test]
    fn all_1d_transforms_and_norms() {
        for len in [1, 2, 3, 5, 8, 13] {
            let input: Vec<Complex<f64>> = (0..len)
                .map(|i| Complex::new((i as f64) * 0.5 - 1.0, ((i * 3) as f64).sin()))
                .collect();
            let a = Array::from_vec(input.clone(), &[len]).unwrap();
            for norm in [Norm::Backward, Norm::Ortho, Norm::Forward] {
                let f = fft(&a, None, -1, norm).unwrap();
                let inv = ifft(&f, None, -1, norm).unwrap();
                for (&g, &w) in inv.to_vec::<Complex<f64>>().unwrap().iter().zip(&input) {
                    assert!(approx_c(g, w, 1e-11));
                }
            }
        }

        // Pad & crop with n
        let x = Array::from_vec(vec![1.0f64, 2.0, 3.0], &[3]).unwrap();
        let pad = fft(&x, Some(5), 0, Norm::Backward).unwrap();
        assert_eq!(pad.shape(), &[5]);
        assert!(approx_c(
            pad.to_vec::<Complex<f64>>().unwrap()[0],
            Complex::new(6.0, 0.0),
            1e-12
        ));
        let crop = fft(&x, Some(2), 0, Norm::Backward).unwrap();
        assert_eq!(crop.shape(), &[2]);

        // rfft / irfft
        let r = rfft(&x, None, -1, Norm::Backward).unwrap();
        assert_eq!(r.shape(), &[2]);
        let back = irfft(&r, Some(3), -1, Norm::Backward).unwrap();
        for (&g, &w) in back.to_vec::<f64>().unwrap().iter().zip(&[1.0, 2.0, 3.0]) {
            assert!(approx_eq(g, w, 1e-11));
        }

        // hfft / ihfft
        let sig = Array::from_vec(vec![1.0f64, 2.0, 3.0, 4.0, 5.0], &[5]).unwrap();
        let hs = ihfft(&sig, None, -1, Norm::Ortho).unwrap();
        let rec = hfft(&hs, Some(5), -1, Norm::Ortho).unwrap();
        for (&g, &w) in rec
            .to_vec::<f64>()
            .unwrap()
            .iter()
            .zip(&[1.0, 2.0, 3.0, 4.0, 5.0])
        {
            assert!(approx_eq(g, w, 1e-11));
        }
    }

    #[test]
    fn all_2d_and_nd_transforms_and_trailing_s() {
        let data: Vec<f64> = (0..12).map(|i| (i as f64) * 0.25 - 1.0).collect();
        let a = Array::from_vec(data.clone(), &[3, 4])
            .unwrap()
            .copy(Order::F);
        let f2 = fft2(&a, None, None, Norm::Ortho).unwrap();
        assert!(f2.is_f_contiguous());
        let i2 = ifft2(&f2, None, None, Norm::Ortho).unwrap();
        for (&g, &w) in real(&i2)
            .unwrap()
            .to_vec::<f64>()
            .unwrap()
            .iter()
            .zip(&data)
        {
            assert!(approx_eq(g, w, 1e-11));
        }

        let rf2 = rfft2(&a, None, None, Norm::Backward).unwrap();
        assert_eq!(rf2.shape(), &[3, 3]);
        let irf2 = irfft2(&rf2, Some(&[3, 4]), None, Norm::Backward).unwrap();
        for (&g, &w) in irf2.to_vec::<f64>().unwrap().iter().zip(&data) {
            assert!(approx_eq(g, w, 1e-11));
        }

        // s given with axes=None uses trailing axes!
        let f_tail = fftn(&a, Some(&[5]), None, Norm::Backward).unwrap();
        assert_eq!(f_tail.shape(), &[3, 5]);
        let r_tail = rfftn(&a, Some(&[6]), None, Norm::Backward).unwrap();
        assert_eq!(r_tail.shape(), &[3, 4]);
        let ir_tail = irfftn(&r_tail, Some(&[6]), None, Norm::Backward).unwrap();
        assert_eq!(ir_tail.shape(), &[3, 6]);

        // axes=Some(&[]) returns copy for fftn/ifftn, error for rfftn/irfftn
        let unchanged = fftn(&a, Some(&[]), Some(&[]), Norm::Backward).unwrap();
        assert_eq!(unchanged.to_vec::<f64>().unwrap(), data);
        assert!(rfftn(&a, Some(&[]), Some(&[]), Norm::Backward).is_err());

        // 10D fftn round-trip
        let d10 = Array::ones(DType::C64, &[1, 2, 1, 1, 1, 1, 1, 1, 1, 3], Order::C).unwrap();
        let fn10 = fftn(&d10, None, Some(&[1, -1]), Norm::Ortho).unwrap();
        assert_eq!(fn10.dtype(), DType::C64);
        let ifn10 = ifftn(&fn10, None, Some(&[1, -1]), Norm::Ortho).unwrap();
        for z in ifn10.to_vec::<Complex<f32>>().unwrap() {
            assert!((z.re - 1.0).abs() < 1e-5 && z.im.abs() < 1e-5);
        }
    }

    #[test]
    fn dtypes_non_contiguous_empty_freq_and_shift() {
        // f32 stays f32/c64, integers promote to c128
        let f32a = Array::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], &[4]).unwrap();
        let f32_fft = fft(&f32a, None, -1, Norm::Backward).unwrap();
        assert_eq!(f32_fft.dtype(), DType::C64);
        assert_eq!(imag(&f32_fft).unwrap().dtype(), DType::F32);

        let i16a = Array::from_vec(vec![1i16, 0, 0, 0], &[4]).unwrap();
        assert_eq!(
            fft(&i16a, None, -1, Norm::Backward).unwrap().dtype(),
            DType::C128
        );

        // Negative-stride reversed view
        let rev = f32a.slice(0, 3, -1, 4).unwrap();
        let rev_r = rfft(&rev, None, 0, Norm::Backward).unwrap();
        let rev_back = irfft(&rev_r, Some(4), 0, Norm::Backward).unwrap();
        assert_eq!(
            rev_back
                .to_vec::<f32>()
                .unwrap()
                .iter()
                .map(|x| x.round())
                .collect::<Vec<_>>(),
            [4.0, 3.0, 2.0, 1.0]
        );

        // Empty array safety
        let e20 = Array::zeros(DType::F64, &[2, 0], Order::C).unwrap();
        let f_pad = fft(&e20, Some(4), 1, Norm::Backward).unwrap();
        assert_eq!(f_pad.shape(), &[2, 4]);
        let e04 = Array::zeros(DType::F64, &[0, 4], Order::C).unwrap();
        assert_eq!(fft(&e04, None, 1, Norm::Backward).unwrap().shape(), &[0, 4]);

        // fftfreq / rfftfreq
        assert_eq!(
            fftfreq(4, 0.5).unwrap().to_vec::<f64>().unwrap(),
            [0.0, 0.5, -1.0, -0.5]
        );
        assert_eq!(
            rfftfreq(5, 0.5).unwrap().to_vec::<f64>().unwrap(),
            [0.0, 0.4, 0.8]
        );
        assert_eq!(fftfreq(0, 1.0).unwrap_err(), Error::InvalidValue);
        assert_eq!(rfftfreq(4, 0.0).unwrap_err(), Error::InvalidValue);

        // fftshift / ifftshift on 10D
        let grid10 = Array::from_vec((0..6i32).collect(), &[1, 1, 1, 1, 1, 1, 1, 1, 2, 3]).unwrap();
        let sh = fftshift(&grid10, None).unwrap();
        assert_eq!(sh.to_vec::<i32>().unwrap(), [5, 3, 4, 2, 0, 1]);
        let un = ifftshift(&sh, None).unwrap();
        assert_eq!(un.to_vec::<i32>().unwrap(), [0, 1, 2, 3, 4, 5]);
        let sh_ax = fftshift(&grid10, Some(&[-1])).unwrap();
        assert_eq!(sh_ax.to_vec::<i32>().unwrap(), [2, 0, 1, 5, 3, 4]);

        // Error paths
        let s0 = Array::from_scalar(Scalar::F64(1.0)).unwrap();
        assert!(matches!(
            fft(&s0, None, -1, Norm::Backward),
            Err(Error::AxisOutOfRange { .. })
        ));
        assert_eq!(
            rfft(&f32_fft, None, 0, Norm::Backward).unwrap_err(),
            Error::InvalidValue
        );
        assert_eq!(
            fft2(&f32a, None, None, Norm::Backward).unwrap_err(),
            Error::AxisOutOfRange { axis: 2, ndim: 1 }
        );
        assert_eq!(
            fftn(&f32a, Some(&[1, 2, 3]), None, Norm::Backward).unwrap_err(),
            Error::ShapeMismatch
        );
    }
}
