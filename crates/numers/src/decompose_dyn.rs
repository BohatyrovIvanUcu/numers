//! Matrix decompositions and linear solvers on [`DynArray`]s.
//!
//! Computations run in `float64` via [`crate::decompose`], returning `float32` if every input
//! is `float32` and `float64` otherwise (with `int32` / `intp` scalars for rank).

use crate::array::{Error, MAX_NDIM, Result};
use crate::decompose::{
    cholesky as cholesky_f64, eigh as eigh_f64, eigvalsh as eigvalsh_f64, inv as inv_f64,
    lstsq as lstsq_f64, pinv as pinv_f64, qr as qr_f64, slogdet_checked, solve as solve_f64,
    svd as svd_f64, svdvals as svdvals_f64,
};
use crate::dyn_array::{DType, DynArray};
use crate::walk::walk;
use crate::{Array, View};

/// Output floating-point dtype: `F32` iff every input is `F32`, else `F64`.
pub(crate) fn float_result_dtype(inputs: &[&DynArray]) -> DType {
    if inputs.iter().all(|a| a.dtype() == DType::F32) {
        DType::F32
    } else {
        DType::F64
    }
}

/// Checks that `dtype` is one of the real numeric types supported by decompositions.
fn is_real_dtype(dtype: DType) -> bool {
    !matches!(dtype, DType::C64 | DType::C128 | DType::Opaque { .. })
}

/// A finite `f64` view over a [`DynArray`], borrowing directly when it is already `F64`.
pub(crate) enum F64Input<'a> {
    Borrowed {
        ptr: *const f64,
        ndim: usize,
        shape: [usize; MAX_NDIM],
        strides: [isize; MAX_NDIM],
        _life: std::marker::PhantomData<&'a DynArray>,
    },
    Owned(DynArray),
}

// SAFETY: `ptr` points into `'a` (a `DynArray` whose `Storage` is `Send + Sync`) and is read-only.
unsafe impl Send for F64Input<'_> {}

impl F64Input<'_> {
    pub(crate) fn view(&self) -> View<'_, f64> {
        match self {
            F64Input::Borrowed {
                ptr,
                ndim,
                shape,
                strides,
                ..
            } => {
                // SAFETY: `load_f64` verified bounds and alignment from `DynArray`.
                unsafe { View::from_raw_parts(*ptr, &shape[..*ndim], &strides[..*ndim]) }
                    .expect("DynArray ndim <= MAX_NDIM")
            }
            F64Input::Owned(arr) => {
                let (ptr, strides) = arr.as_raw::<f64>().expect("owned is F64");
                // SAFETY: `arr` is a valid `DynArray` of `F64`.
                unsafe { View::from_raw_parts(ptr, arr.shape(), &strides[..arr.ndim()]) }
                    .expect("DynArray ndim <= MAX_NDIM")
            }
        }
    }

    pub(crate) fn shape(&self) -> &[usize] {
        match self {
            F64Input::Borrowed { ndim, shape, .. } => &shape[..*ndim],
            F64Input::Owned(arr) => arr.shape(),
        }
    }

    pub(crate) fn frobenius_norm(&self) -> f64 {
        let v = self.view();
        let s = v.layout.strides();
        let mut sum_sq = 0.0f64;
        walk(v.shape(), [s], |[at], len, [step]| unsafe {
            let p = v.ptr.offset(at);
            for i in 0..len as isize {
                let x = *p.offset(i * step);
                sum_sq += x * x;
            }
        });
        sum_sq.sqrt()
    }
}

fn check_finite_f64(a: &DynArray) -> Result<()> {
    let (ptr, strides) = a.as_raw::<f64>().ok_or(Error::InvalidValue)?;
    let ndim = a.ndim();
    let mut ok = true;
    walk(a.shape(), [&strides[..ndim]], |[at], len, [step]| {
        if !ok {
            return;
        }
        // SAFETY: `DynArray` guarantees all reachable elements are in bounds and aligned.
        unsafe {
            let p = ptr.offset(at);
            if step == 1 {
                ok = std::slice::from_raw_parts(p, len)
                    .iter()
                    .all(|x| x.is_finite());
            } else {
                for i in 0..len as isize {
                    if !(*p.offset(i * step)).is_finite() {
                        ok = false;
                        break;
                    }
                }
            }
        }
    });
    ok.then_some(()).ok_or(Error::InvalidValue)
}

/// Converts a [`DynArray`] of any real numeric type into a finite [`F64Input`] without copying
/// when `a` is already `DType::F64`.
pub(crate) fn load_f64<'a>(
    a: &'a DynArray,
    allowed_ndims: &[usize],
    allow_empty: bool,
) -> Result<F64Input<'a>> {
    if !allowed_ndims.is_empty() && !allowed_ndims.contains(&a.ndim()) {
        return Err(Error::ShapeMismatch);
    }
    if !allow_empty && a.shape().contains(&0) {
        return Err(Error::Empty);
    }
    if !is_real_dtype(a.dtype()) {
        return Err(Error::InvalidValue);
    }
    if a.dtype() == DType::F64 {
        check_finite_f64(a)?;
        let (ptr, strides) = a.as_raw::<f64>().ok_or(Error::InvalidValue)?;
        let mut shape = [1; MAX_NDIM];
        shape[..a.ndim()].copy_from_slice(a.shape());
        return Ok(F64Input::Borrowed {
            ptr,
            ndim: a.ndim(),
            shape,
            strides,
            _life: std::marker::PhantomData,
        });
    }
    let f64_arr = a.astype(DType::F64)?;
    check_finite_f64(&f64_arr)?;
    Ok(F64Input::Owned(f64_arr))
}

/// Checks whether all values in `data` fit in `dtype` without NaN or unexpected Inf.
pub(crate) fn fits_float(dtype: DType, data: &[f64], allow_inf: bool) -> bool {
    data.iter().all(|&x| {
        if x.is_nan() {
            return false;
        }
        if !allow_inf && !x.is_finite() {
            return false;
        }
        dtype == DType::F64 || !x.is_finite() || (x as f32).is_finite()
    })
}

/// Converts an [`Array<f64>`] into a [`DynArray`] of `out_dtype` (`F32` or `F64`), checking bounds.
pub(crate) fn store_f64(arr: Array<f64>, out_dtype: DType, allow_inf: bool) -> Result<DynArray> {
    if !fits_float(out_dtype, arr.as_slice(), allow_inf) {
        return Err(Error::InvalidValue);
    }
    let shape = arr.shape().to_vec();
    match out_dtype {
        DType::F32 => {
            let v: Vec<f32> = arr.into_vec().into_iter().map(|x| x as f32).collect();
            DynArray::from_vec(v, &shape)
        }
        _ => DynArray::from_vec(arr.into_vec(), &shape),
    }
}

/// Converts a scalar `f64` into a 0-d [`DynArray`] of `out_dtype` (`F32` or `F64`).
pub(crate) fn store_scalar_f64(x: f64, out_dtype: DType, allow_inf: bool) -> Result<DynArray> {
    if !fits_float(out_dtype, &[x], allow_inf) {
        return Err(Error::InvalidValue);
    }
    match out_dtype {
        DType::F32 => DynArray::from_vec(vec![x as f32], &[]),
        _ => DynArray::from_vec(vec![x], &[]),
    }
}

/// `x` with `a @ x == b`, where `a` is 2-D square and `b` is 1-D or 2-D.
pub fn solve(a: &DynArray, b: &DynArray) -> Result<DynArray> {
    let out_dtype = float_result_dtype(&[a, b]);
    let a64 = load_f64(a, &[2], false)?;
    let b64 = load_f64(b, &[1, 2], false)?;
    let x = solve_f64(&a64.view(), &b64.view())?;
    store_f64(x, out_dtype, false)
}

/// The inverse of a 2-D square matrix.
pub fn inv(a: &DynArray) -> Result<DynArray> {
    let out_dtype = float_result_dtype(&[a]);
    let a64 = load_f64(a, &[2], false)?;
    let x = inv_f64(&a64.view())?;
    store_f64(x, out_dtype, false)
}

/// The determinant of a 2-D square matrix, as a 0-d [`DynArray`].
pub fn det(a: &DynArray) -> Result<DynArray> {
    let out_dtype = float_result_dtype(&[a]);
    let a64 = load_f64(a, &[2], false)?;
    let (sign, log, near) = slogdet_checked(&a64.view())?;
    let x = sign * log.exp();
    if near || !x.is_finite() {
        return Err(Error::Singular);
    }
    store_scalar_f64(x, out_dtype, false)
}

/// `(sign, logabsdet)` of a 2-D square matrix, each as a 0-d [`DynArray`].
pub fn slogdet(a: &DynArray) -> Result<(DynArray, DynArray)> {
    let out_dtype = float_result_dtype(&[a]);
    let a64 = load_f64(a, &[2], false)?;
    let (sign, log, near) = slogdet_checked(&a64.view())?;
    if near {
        return Err(Error::Singular);
    }
    Ok((
        store_scalar_f64(sign, out_dtype, false)?,
        store_scalar_f64(log, out_dtype, false)?,
    ))
}

/// Cholesky factor (`L` when `!upper`, `U` when `upper`) of a 2-D positive-definite matrix.
pub fn cholesky(a: &DynArray, upper: bool) -> Result<DynArray> {
    let out_dtype = float_result_dtype(&[a]);
    let a64 = load_f64(a, &[2], false)?;
    let n = a64.shape()[0];
    let l = cholesky_f64(&a64.view(), upper)?;
    // Pivots near zero: LAPACK may find one that is not positive.
    let pivots = (0..n).map(|i| l.as_slice()[i * n + i].powi(2));
    let (low, high) = pivots.fold((f64::INFINITY, 0.0f64), |(lo, hi), x| {
        (lo.min(x), hi.max(x))
    });
    if low <= n as f64 * f64::EPSILON * high {
        return Err(Error::NotPositiveDefinite);
    }
    store_f64(l, out_dtype, false)
}

/// Eigenvalues and eigenvectors `(w, v)` of a 2-D symmetric matrix.
pub fn eigh(a: &DynArray, upper: bool) -> Result<(DynArray, DynArray)> {
    let out_dtype = float_result_dtype(&[a]);
    let a64 = load_f64(a, &[2], false)?;
    let (w, v) = eigh_f64(&a64.view(), upper)?;
    Ok((
        store_f64(w, out_dtype, false)?,
        store_f64(v, out_dtype, false)?,
    ))
}

/// Eigenvalues of a 2-D symmetric matrix.
pub fn eigvalsh(a: &DynArray, upper: bool) -> Result<DynArray> {
    let out_dtype = float_result_dtype(&[a]);
    let a64 = load_f64(a, &[2], false)?;
    let w = eigvalsh_f64(&a64.view(), upper)?;
    store_f64(w, out_dtype, false)
}

/// Singular value decomposition `(u, s, vh)` of a 2-D matrix.
pub fn svd(a: &DynArray, full_matrices: bool) -> Result<(DynArray, DynArray, DynArray)> {
    let out_dtype = float_result_dtype(&[a]);
    let a64 = load_f64(a, &[2], false)?;
    let (u, s, vh) = svd_f64(&a64.view(), full_matrices)?;
    Ok((
        store_f64(u, out_dtype, false)?,
        store_f64(s, out_dtype, false)?,
        store_f64(vh, out_dtype, false)?,
    ))
}

/// Singular values of a 2-D matrix.
pub fn svdvals(a: &DynArray) -> Result<DynArray> {
    let out_dtype = float_result_dtype(&[a]);
    let a64 = load_f64(a, &[2], false)?;
    let s = svdvals_f64(&a64.view())?;
    store_f64(s, out_dtype, false)
}

/// QR decomposition `(q, r)` of a 2-D matrix.
pub fn qr(a: &DynArray, complete: bool) -> Result<(DynArray, DynArray)> {
    let out_dtype = float_result_dtype(&[a]);
    let a64 = load_f64(a, &[2], false)?;
    let (q, r) = qr_f64(&a64.view(), complete)?;
    Ok((
        store_f64(q, out_dtype, false)?,
        store_f64(r, out_dtype, false)?,
    ))
}

/// Least-squares fit `(x, residuals, rank, s)` for 2-D `a` and 1-D or 2-D `b`.
pub fn lstsq(
    a: &DynArray,
    b: &DynArray,
    rcond: Option<f64>,
) -> Result<(DynArray, DynArray, DynArray, DynArray)> {
    let out_dtype = float_result_dtype(&[a, b]);
    let a64 = load_f64(a, &[2], false)?;
    let b64 = load_f64(b, &[1, 2], false)?;
    let side = a64.shape()[0].max(a64.shape()[1]);
    let rcond_val = rcond.unwrap_or(f64::EPSILON * side as f64);
    if !rcond_val.is_finite() || rcond_val < 0.0 {
        return Err(Error::InvalidValue);
    }
    let fit = lstsq_f64(&a64.view(), &b64.view(), Some(rcond_val))?;
    let rank_i32 = i32::try_from(fit.rank).map_err(|_| Error::InvalidValue)?;
    let rank = DynArray::from_vec(vec![rank_i32], &[])?;
    Ok((
        store_f64(fit.x, out_dtype, false)?,
        store_f64(fit.residuals, out_dtype, false)?,
        rank,
        store_f64(fit.s, out_dtype, false)?,
    ))
}

/// Moore-Penrose pseudo-inverse of a 2-D matrix.
pub fn pinv(a: &DynArray, rcond: f64) -> Result<DynArray> {
    let out_dtype = float_result_dtype(&[a]);
    let a64 = load_f64(a, &[2], false)?;
    // NumPy casts singular values to float32 on the way, which may overflow. None exceeds the
    // Frobenius norm of the matrix.
    let length = a64.frobenius_norm();
    if !fits_float(out_dtype, &[length], false) {
        return Err(Error::InvalidValue);
    }
    let x = pinv_f64(&a64.view(), rcond)?;
    store_f64(x, out_dtype, false)
}

/// Matrix rank of a 2-D matrix, as a 0-d `intp` [`DynArray`].
pub fn matrix_rank(a: &DynArray) -> Result<DynArray> {
    let in_dtype = float_result_dtype(&[a]);
    let a64 = load_f64(a, &[2], false)?;
    let n = a64.shape()[0].max(a64.shape()[1]);
    let s = svdvals_f64(&a64.view())?;
    let sv = s.as_slice();
    if !fits_float(in_dtype, sv, false) {
        return Err(Error::InvalidValue);
    }
    // Compare in the result precision, as NumPy casts singular values first.
    let rank = match in_dtype {
        DType::F32 => {
            let s32: Vec<f32> = sv.iter().map(|&x| x as f32).collect();
            let tol = s32.iter().copied().fold(0.0, f32::max) * (n as f32 * f32::EPSILON);
            s32.iter().filter(|&&x| x > tol).count()
        }
        _ => {
            let tol = sv.iter().copied().fold(0.0, f64::max) * (n as f64 * f64::EPSILON);
            sv.iter().filter(|&&x| x > tol).count()
        }
    };
    if size_of::<usize>() == 8 {
        DynArray::from_vec(vec![rank as i64], &[])
    } else {
        DynArray::from_vec(vec![rank as i32], &[])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solve_and_inv_preserve_f32_and_promote_others() {
        let a32 = DynArray::from_vec(vec![2.0f32, 0.0, 0.0, 4.0], &[2, 2]).unwrap();
        let b32 = DynArray::from_vec(vec![2.0f32, 8.0], &[2]).unwrap();
        let x32 = solve(&a32, &b32).unwrap();
        assert_eq!(x32.dtype(), DType::F32);
        assert_eq!(x32.to_vec::<f32>().unwrap(), [1.0, 2.0]);

        let ai = DynArray::from_vec(vec![2i32, 0, 0, 4], &[2, 2]).unwrap();
        let inv_ai = inv(&ai).unwrap();
        assert_eq!(inv_ai.dtype(), DType::F64);
        assert_eq!(inv_ai.to_vec::<f64>().unwrap(), [0.5, 0.0, 0.0, 0.25]);

        let x_mix = solve(&a32, &DynArray::from_vec(vec![2i64, 8], &[2]).unwrap()).unwrap();
        assert_eq!(x_mix.dtype(), DType::F64);
        assert_eq!(x_mix.to_vec::<f64>().unwrap(), [1.0, 2.0]);
    }

    #[test]
    fn det_slogdet_and_cholesky() {
        let a = DynArray::from_vec(vec![0.0f64, 2.0, 3.0, 0.0], &[2, 2]).unwrap();
        let d = det(&a).unwrap();
        assert_eq!(d.ndim(), 0);
        assert!((d.to_vec::<f64>().unwrap()[0] - (-6.0)).abs() < 1e-12);

        let (s, l) = slogdet(&a).unwrap();
        assert_eq!(s.to_vec::<f64>().unwrap(), [-1.0]);
        assert!((l.to_vec::<f64>().unwrap()[0] - 6.0f64.ln()).abs() < 1e-12);

        let spd = DynArray::from_vec(vec![4.0f32, 2.0, 2.0, 5.0], &[2, 2]).unwrap();
        let chol = cholesky(&spd, false).unwrap();
        assert_eq!(chol.dtype(), DType::F32);
        assert!((chol.to_vec::<f32>().unwrap()[0] - 2.0).abs() < 1e-6);
    }

    #[test]
    fn decompositions_and_rank() {
        let sym = DynArray::from_vec(vec![2.0f64, 0.0, 0.0, 5.0], &[2, 2]).unwrap();
        let w = eigvalsh(&sym, false).unwrap();
        assert_eq!(w.to_vec::<f64>().unwrap(), [2.0, 5.0]);
        let (ew, ev) = eigh(&sym, true).unwrap();
        assert_eq!(ew.to_vec::<f64>().unwrap(), [2.0, 5.0]);
        assert_eq!(ev.shape(), &[2, 2]);

        let rect = DynArray::from_vec(vec![3.0f64, 0.0, 4.0, 0.0, 0.0, 1.0], &[3, 2]).unwrap();
        let (u, s, vh) = svd(&rect, false).unwrap();
        assert_eq!(
            (u.shape(), s.shape(), vh.shape()),
            (&[3, 2][..], &[2][..], &[2, 2][..])
        );
        assert_eq!(svdvals(&rect).unwrap().shape(), &[2]);

        let (q, r) = qr(&rect, true).unwrap();
        assert_eq!((q.shape(), r.shape()), (&[3, 3][..], &[3, 2][..]));

        let b = DynArray::from_vec(vec![1.0f64, 2.0, 3.0], &[3]).unwrap();
        let (x, res, rank, ls) = lstsq(&rect, &b, None).unwrap();
        assert_eq!(
            (x.shape(), res.shape(), rank.ndim(), ls.shape()),
            (&[2][..], &[1][..], 0, &[2][..])
        );
        assert_eq!(rank.dtype(), DType::I32);
        assert_eq!(rank.to_vec::<i32>().unwrap(), [2]);

        let p = pinv(&rect, 1e-15).unwrap();
        assert_eq!(p.shape(), &[2, 3]);

        let sing = DynArray::from_vec(vec![1.0f64, 2.0, 2.0, 4.0], &[2, 2]).unwrap();
        let rk = matrix_rank(&sing).unwrap();
        assert_eq!(rk.ndim(), 0);
        assert_eq!(rk.to_vec::<i64>().unwrap(), [1]);
    }
}
