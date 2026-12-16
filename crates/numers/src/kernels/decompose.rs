//! Solving and decomposing matrices of `f64`, with faer.
//!
//! NumPy computes all of these in `float64` as well. Results may differ from LAPACK's in the last
//! bits, and eigenvectors and singular vectors may have the other sign: both are correct.

use faer::linalg::solvers::DenseSolveCore;
use faer::{Mat, MatRef, Side};

use crate::kernels::typed::{Array, AsView, View};
use crate::{Error, Result};

/// A matrix, or a vector as a column.
pub(crate) fn load(a: View<'_, f64>) -> Result<Mat<f64>> {
    let s = a.layout.strides();
    let (m, n, rs, cs) = match *a.shape() {
        [m, n] => (m, n, s[0], s[1]),
        [m] => (m, 1, s[0], 0),
        _ => return Err(Error::ShapeMismatch),
    };
    // SAFETY: the positions are inside the view.
    Ok(Mat::from_fn(m, n, |i, j| unsafe {
        *a.ptr.offset(i as isize * rs + j as isize * cs)
    }))
}

fn square(a: View<'_, f64>) -> Result<Mat<f64>> {
    let two = a.shape().len() == 2;
    let a = load(a)?;
    if !two || a.nrows() != a.ncols() {
        return Err(Error::ShapeMismatch);
    }
    Ok(a)
}

fn store(m: MatRef<'_, f64>) -> Array<f64> {
    let data = (0..m.nrows())
        .flat_map(|i| (0..m.ncols()).map(move |j| *m.get(i, j)))
        .collect();
    Array::from_vec(data, &[m.nrows(), m.ncols()]).expect("the shape fits")
}

fn vector(data: Vec<f64>) -> Array<f64> {
    let n = data.len();
    Array::from_vec(data, &[n]).expect("one axis")
}

/// `x * 2^e`, exact unless the result is subnormal.
pub(crate) fn times_pow2(x: f64, mut e: i32) -> f64 {
    let mut x = x;
    while e.abs() > 1000 {
        let step = 1000 * e.signum();
        x *= 2f64.powi(step);
        e -= step;
    }
    x * 2f64.powi(e)
}

/// `a` scaled by a power of two `2^-e` if its elements are tiny or huge, and `e`. faer squares
/// elements on the way and loses them to underflow; LAPACK scales too.
pub(crate) fn balanced(a: Mat<f64>) -> (Mat<f64>, i32) {
    let big = (0..a.ncols())
        .flat_map(|j| (0..a.nrows()).map(move |i| (i, j)))
        .fold(0.0, |m: f64, (i, j)| m.max(a.get(i, j).abs()));
    if big == 0.0 || (2f64.powi(-400)..2f64.powi(400)).contains(&big) {
        return (a, 0);
    }
    let e = big.log2().round() as i32;
    (
        Mat::from_fn(a.nrows(), a.ncols(), |i, j| times_pow2(*a.get(i, j), -e)),
        e,
    )
}

/// The thin or full SVD: `u`, the singular values and `v`.
fn decompose_svd(a: Mat<f64>, full: bool) -> Result<(Mat<f64>, Vec<f64>, Mat<f64>)> {
    let (a, e) = balanced(a);
    let svd = if full { a.svd() } else { a.thin_svd() };
    let svd = svd.map_err(|_| Error::NoConvergence)?;
    let s = svd
        .S()
        .column_vector()
        .iter()
        .map(|&s| times_pow2(s, e))
        .collect();
    Ok((svd.U().to_owned(), s, svd.V().to_owned()))
}

/// Whether the smallest pivot is at most `n·ε` times the largest: singular to working precision.
/// Then faer and LAPACK, which round differently, may not agree whether it is singular at all.
fn near_singular(lu: &faer::linalg::solvers::PartialPivLu<f64>) -> bool {
    let u = lu.U();
    let (low, high) = (0..u.nrows())
        .map(|i| u.get(i, i).abs())
        .fold((f64::INFINITY, 0.0f64), |(l, h), x| (l.min(x), h.max(x)));
    low <= u.nrows() as f64 * f64::EPSILON * high
}

/// The LU decomposition, or `Error::Singular` if the matrix is singular to working precision.
fn lu(a: &Mat<f64>) -> Result<faer::linalg::solvers::PartialPivLu<f64>> {
    let lu = a.partial_piv_lu();
    match near_singular(&lu) {
        true => Err(Error::Singular),
        false => Ok(lu),
    }
}

/// `x` with `a @ x == b`, where `b` is a vector or a matrix. `Error::Singular` if `a` is singular to
/// working precision: its smallest LU pivot is at most `n·ε` times the largest.
///
/// ```
/// # use numers::{Array, Error, solve};
/// let a = Array::from_vec(vec![2.0, 0.0, 0.0, 4.0], &[2, 2])?;
/// let b = Array::from_vec(vec![2.0, 2.0], &[2])?;
/// assert_eq!(solve(&a, &b)?.as_slice(), &[1.0, 0.5]);
/// assert_eq!(solve(&Array::zeros(&[2, 2])?, &b).unwrap_err(), Error::Singular);
/// # Ok::<(), numers::Error>(())
/// ```
/// From 1024 x 1024, threads pay off, as for `crate::kernels::par::GEMM_THREADS`.
pub(crate) fn big(a: &impl AsView<f64>) -> bool {
    a.as_view().shape().iter().product::<usize>() >= 1 << 20
}

pub fn solve(a: &impl AsView<f64>, b: &impl AsView<f64>) -> Result<Array<f64>> {
    // SAFETY: the inputs are only read.
    unsafe {
        crate::kernels::par::faer(big(a), || {
            let (a, b) = (square(a.as_view())?, b.as_view());
            let one = b.shape().len() == 1;
            let b = load(b)?;
            if b.nrows() != a.nrows() {
                return Err(Error::ShapeMismatch);
            }
            let x = store(faer::linalg::solvers::Solve::solve(&lu(&a)?, &b).as_ref());
            if one {
                return Ok(vector(x.into_vec()));
            }
            Ok(x)
        })
    }
}

/// The inverse matrix, or `Error::Singular` as in [`solve`].
///
/// ```
/// # use numers::{Array, inv};
/// let a = Array::from_vec(vec![2.0, 0.0, 0.0, 4.0], &[2, 2])?;
/// assert_eq!(inv(&a)?.as_slice(), &[0.5, 0.0, 0.0, 0.25]);
/// # Ok::<(), numers::Error>(())
/// ```
pub fn inv(a: &impl AsView<f64>) -> Result<Array<f64>> {
    // SAFETY: the inputs are only read.
    unsafe {
        crate::kernels::par::faer(big(a), || {
            Ok(store(lu(&square(a.as_view())?)?.inverse().as_ref()))
        })
    }
}

/// The sign of the determinant (0 for a singular matrix) and the logarithm of its absolute value.
///
/// ```
/// # use numers::{Array, slogdet};
/// let a = Array::from_vec(vec![0.0, 2.0, 3.0, 0.0], &[2, 2])?;
/// assert_eq!(slogdet(&a)?, (-1.0, 6.0_f64.ln()));
/// # Ok::<(), numers::Error>(())
/// ```
pub fn slogdet(a: &impl AsView<f64>) -> Result<(f64, f64)> {
    // SAFETY: the inputs are only read.
    unsafe {
        crate::kernels::par::faer(big(a), || {
            slogdet_checked(a).map(|(sign, log, _)| (sign, log))
        })
    }
}

/// [`slogdet`], and whether the matrix is singular to working precision.
pub fn slogdet_checked(a: &impl AsView<f64>) -> Result<(f64, f64, bool)> {
    // SAFETY: the inputs are only read.
    unsafe {
        crate::kernels::par::faer(big(a), || {
            let a = square(a.as_view())?;
            let lu = a.partial_piv_lu();
            let near = near_singular(&lu);
            let (forward, _) = lu.P().arrays();
            // Each cycle of the permutation of length k is k - 1 swaps.
            let mut seen = vec![false; forward.len()];
            let mut sign = 1.0;
            for start in 0..forward.len() {
                let mut i = start;
                while !seen[i] {
                    seen[i] = true;
                    i = forward[i];
                    if i != start && !seen[i] {
                        sign = -sign;
                    }
                }
            }
            let mut log = 0.0;
            // As NumPy: in order along the diagonal.
            for i in 0..a.nrows() {
                let x = *lu.U().get(i, i);
                if x == 0.0 {
                    return Ok((0.0, f64::NEG_INFINITY, near));
                }
                if x < 0.0 {
                    sign = -sign;
                }
                log += x.abs().ln();
            }
            Ok((sign, log, near))
        })
    }
}

/// The determinant. Computed as NumPy does, from [`slogdet`]: `sign * exp(log)`.
pub fn det(a: &impl AsView<f64>) -> Result<f64> {
    // SAFETY: the inputs are only read.
    unsafe {
        crate::kernels::par::faer(big(a), || {
            let (sign, log) = slogdet(a)?;
            Ok(sign * log.exp())
        })
    }
}

/// `L` with `a == L @ L.T`, from the lower triangle of `a`; the upper one is ignored. With
/// `upper`, `U` with `a == U.T @ U` from the upper triangle.
pub fn cholesky(a: &impl AsView<f64>, upper: bool) -> Result<Array<f64>> {
    // SAFETY: the inputs are only read.
    unsafe {
        crate::kernels::par::faer(big(a), || {
            let a = square(a.as_view())?;
            let side = if upper { Side::Upper } else { Side::Lower };
            let l = a.llt(side).map_err(|_| Error::NotPositiveDefinite)?;
            let l = l.L();
            Ok(store(if upper { l.transpose() } else { l }))
        })
    }
}

/// The eigenvalues in ascending order and the eigenvectors (columns) of a symmetric matrix, from its
/// lower triangle (or upper, with `upper`).
///
/// ```
/// # use numers::{Array, eigh};
/// let a = Array::from_vec(vec![2.0, 0.0, 0.0, 1.0], &[2, 2])?;
/// let (w, v) = eigh(&a, false)?;
/// assert_eq!(w.as_slice(), &[1.0, 2.0]);
/// assert_eq!(v.as_slice().iter().map(|x: &f64| x.abs()).collect::<Vec<_>>(), [0.0, 1.0, 1.0, 0.0]);
/// # Ok::<(), numers::Error>(())
/// ```
pub fn eigh(a: &impl AsView<f64>, upper: bool) -> Result<(Array<f64>, Array<f64>)> {
    // SAFETY: the inputs are only read.
    unsafe {
        crate::kernels::par::faer(big(a), || {
            let a = square(a.as_view())?;
            let side = if upper { Side::Upper } else { Side::Lower };
            let (a, scale) = balanced(a);
            let e = a
                .self_adjoint_eigen(side)
                .map_err(|_| Error::NoConvergence)?;
            let w = e
                .S()
                .column_vector()
                .iter()
                .map(|&w| times_pow2(w, scale))
                .collect();
            Ok((vector(w), store(e.U())))
        })
    }
}

/// The eigenvalues of a symmetric matrix in ascending order, see [`eigh`].
pub fn eigvalsh(a: &impl AsView<f64>, upper: bool) -> Result<Array<f64>> {
    // SAFETY: the inputs are only read.
    unsafe {
        crate::kernels::par::faer(big(a), || {
            let a = square(a.as_view())?;
            let side = if upper { Side::Upper } else { Side::Lower };
            let (a, scale) = balanced(a);
            let w = a
                .self_adjoint_eigenvalues(side)
                .map_err(|_| Error::NoConvergence)?;
            Ok(vector(
                w.into_iter().map(|w| times_pow2(w, scale)).collect(),
            ))
        })
    }
}

/// `(u, s, vh)` with `a == u @ diag(s) @ vh` and `s` in descending order. With `full`, `u` and
/// `vh` are square; otherwise they have only as many columns and rows as `s` has elements.
///
/// ```
/// # use numers::{Array, svd};
/// let a = Array::from_vec(vec![0.0, 2.0, 3.0, 0.0], &[2, 2])?;
/// let (_, s, _) = svd(&a, false)?;
/// assert_eq!(s.as_slice(), &[3.0, 2.0]);
/// # Ok::<(), numers::Error>(())
/// ```
pub fn svd(a: &impl AsView<f64>, full: bool) -> Result<(Array<f64>, Array<f64>, Array<f64>)> {
    // SAFETY: the inputs are only read.
    unsafe {
        crate::kernels::par::faer(big(a), || {
            let (u, s, v) = decompose_svd(load(a.as_view())?, full)?;
            Ok((store(u.as_ref()), vector(s), store(v.transpose())))
        })
    }
}

/// The singular values in descending order, see [`svd`].
pub fn svdvals(a: &impl AsView<f64>) -> Result<Array<f64>> {
    // SAFETY: the inputs are only read.
    unsafe {
        crate::kernels::par::faer(big(a), || {
            let (a, scale) = balanced(load(a.as_view())?);
            let s = a.singular_values().map_err(|_| Error::NoConvergence)?;
            Ok(vector(
                s.into_iter().map(|s| times_pow2(s, scale)).collect(),
            ))
        })
    }
}

/// `(q, r)` with `a == q @ r`, orthonormal columns in `q` and `r` upper triangular. With
/// `complete`, `q` is square; otherwise it has as many columns as the shorter side of `a`.
///
/// ```
/// # use numers::{Array, qr};
/// let a = Array::from_vec(vec![3.0, 0.0, 4.0, 0.0, 0.0, 1.0], &[3, 2])?;
/// let (q, r) = qr(&a, false)?;
/// assert_eq!((q.shape(), r.shape()), (&[3, 2][..], &[2, 2][..]));
/// assert!((r.as_slice()[0].abs() - 5.0).abs() < 1e-12 && r.as_slice()[2] == 0.0);
/// # Ok::<(), numers::Error>(())
/// ```
pub fn qr(a: &impl AsView<f64>, complete: bool) -> Result<(Array<f64>, Array<f64>)> {
    // SAFETY: the inputs are only read.
    unsafe {
        crate::kernels::par::faer(big(a), || {
            let (a, e) = balanced(load(a.as_view())?);
            let (m, n) = a.shape();
            let qr = a.qr();
            let r = if complete { qr.R() } else { qr.thin_R() };
            let rows = if complete { m } else { r.nrows() };
            let r = Mat::from_fn(rows, n, |i, j| match i < r.nrows() {
                true => times_pow2(*r.get(i, j), e),
                false => 0.0,
            });
            let q = if complete {
                qr.compute_Q()
            } else {
                qr.compute_thin_Q()
            };
            Ok((store(q.as_ref()), store(r.as_ref())))
        })
    }
}

/// The least-squares solution of `a @ x == b`, from [`lstsq`].
#[derive(Clone, Debug, PartialEq)]
pub struct Lstsq {
    /// The shape of `b` with `a`'s columns in place of its rows.
    pub x: Array<f64>,
    /// The squared length of `b - a @ x` for each column of `b`; empty unless `a` has more rows
    /// than columns and full rank.
    pub residuals: Array<f64>,
    pub rank: usize,
    /// The singular values of `a`.
    pub s: Array<f64>,
}

/// `x` that makes `a @ x` closest to `b`, the shortest of them if there are many. Singular values
/// up to `rcond` times the largest count as zero; `None` means machine precision times the longer
/// side of `a`, NumPy's default.
///
/// ```
/// # use numers::{Array, lstsq};
/// let a = Array::from_vec(vec![1.0, 1.0, 1.0], &[3, 1])?;
/// let b = Array::from_vec(vec![1.0, 2.0, 6.0], &[3])?;
/// let fit = lstsq(&a, &b, None)?;
/// assert!((fit.x.as_slice()[0] - 3.0).abs() < 1e-12 && (fit.residuals.as_slice()[0] - 14.0).abs() < 1e-12);
/// # Ok::<(), numers::Error>(())
/// ```
pub fn lstsq(a: &impl AsView<f64>, b: &impl AsView<f64>, rcond: Option<f64>) -> Result<Lstsq> {
    // SAFETY: the inputs are only read.
    unsafe {
        crate::kernels::par::faer(big(a), || {
            let (a, b) = (load(a.as_view())?, b.as_view());
            let one = b.shape().len() == 1;
            let b = load(b)?;
            let (m, n) = a.shape();
            if b.nrows() != m {
                return Err(Error::ShapeMismatch);
            }
            let (u, s, v) = decompose_svd(a.clone(), false)?;
            let cutoff =
                rcond.unwrap_or(f64::EPSILON * m.max(n) as f64) * s.first().copied().unwrap_or(0.0);
            let rank = s.iter().filter(|&&s| s > cutoff).count();
            // x = V diag(1/s) U^T b, without the small singular values.
            let mut c = u.transpose() * &b;
            for (i, &s) in s.iter().enumerate() {
                let scale = if s > cutoff { 1.0 / s } else { 0.0 };
                (0..c.ncols()).for_each(|j| *c.get_mut(i, j) *= scale);
            }
            let x = &v * &c;
            let residuals = match rank == n && m > n {
                true => {
                    let r = &b - &a * &x;
                    (0..r.ncols())
                        .map(|j| (0..m).map(|i| r.get(i, j).powi(2)).sum())
                        .collect()
                }
                false => Vec::new(),
            };
            let x = store(x.as_ref());
            Ok(Lstsq {
                x: if one { vector(x.into_vec()) } else { x },
                residuals: vector(residuals),
                rank,
                s: vector(s),
            })
        })
    }
}

/// The pseudo-inverse. Singular values up to `rcond` times the largest count as zero; NumPy's
/// default is `1e-15`.
pub fn pinv(a: &impl AsView<f64>, rcond: f64) -> Result<Array<f64>> {
    // SAFETY: the inputs are only read.
    unsafe {
        crate::kernels::par::faer(big(a), || {
            let (u, s, mut v) = decompose_svd(load(a.as_view())?, false)?;
            let cutoff = rcond * s.iter().copied().fold(0.0, f64::max);
            for (j, &s) in s.iter().enumerate() {
                let scale = if s > cutoff { 1.0 / s } else { 0.0 };
                (0..v.nrows()).for_each(|i| *v.get_mut(i, j) *= scale);
            }
            Ok(store((&v * u.transpose()).as_ref()))
        })
    }
}

/// How many singular values exceed the largest times machine precision times the longer side.
///
/// ```
/// # use numers::{Array, matrix_rank};
/// let a = Array::from_vec(vec![1.0, 2.0, 2.0, 4.0], &[2, 2])?;
/// assert_eq!(matrix_rank(&a)?, 1);
/// # Ok::<(), numers::Error>(())
/// ```
pub fn matrix_rank(a: &impl AsView<f64>) -> Result<usize> {
    // SAFETY: the inputs are only read.
    unsafe {
        crate::kernels::par::faer(big(a), || {
            let side = a.as_view().shape().iter().copied().max().unwrap_or(0);
            let s = svdvals(a)?;
            let tol = s.as_slice().iter().copied().fold(0.0, f64::max) * side as f64 * f64::EPSILON;
            Ok(s.as_slice().iter().filter(|&&s| s > tol).count())
        })
    }
}
