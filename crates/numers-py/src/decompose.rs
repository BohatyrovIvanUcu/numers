//! `numpy.linalg.solve`, `inv`, `det` and the decompositions. NumPy computes them in float64
//! and gives float32 back only if every input is float32; so do we.
//!
//! Errors go to NumPy, which explains them in its own words. So do matrices that are singular to
//! working precision: faer and LAPACK round differently and may not agree whether they are
//! singular at all.

use std::ptr::null_mut;

use numers::Array;
use pyo3::ffi::{self, PyObject};
use pyo3::prelude::*;
use pyo3::types::PyTuple;

use crate::array::Types;
use crate::function::{Named, arguments};
use crate::linalg::watched;
use crate::operand::{Kind, Operand};
use crate::reduce::flag;
use crate::sort::{array, is_text, target};
use crate::ufunc::{new_array, new_scalar};

type Output = Option<*mut PyObject>;

/// The elements as float64, if there are some and all are finite. NumPy deals with the rest.
unsafe fn load(a: &mut Operand, ndim: &[usize]) -> Option<Array<f64>> {
    let shape = a.shape().to_vec();
    if !ndim.contains(&a.ndim) || shape.contains(&0) {
        return None;
    }
    unsafe {
        a.convert(Kind::F64);
        a.flatten();
        let data = std::slice::from_raw_parts(a.data().cast::<f64>(), a.shape[0]);
        data.iter().all(|x| x.is_finite()).then_some(())?;
        Array::from_vec(data.to_vec(), &shape).ok()
    }
}

/// float32 if all are float32.
fn result(x: &[&Operand]) -> Kind {
    match x.iter().all(|x| x.kind == Kind::F32) {
        true => Kind::F32,
        false => Kind::F64,
    }
}

/// Runs `f` with other Python threads free to run if it is a lot of work.
unsafe fn run<R>(
    py: Python<'_>,
    n: usize,
    f: impl FnOnce() -> numers::Result<R>,
    give: impl FnOnce(R) -> Output,
) -> Output {
    let mut r = None;
    unsafe { watched(py, Kind::Bool, n.saturating_pow(3), || r = Some(f())) };
    give(r?.ok()?)
}

/// `None` if a value overflowed, or does not fit in float32: NumPy may warn, and with the finite
/// inputs we take, only close to overflow would it be needed.
fn fit(kind: Kind, x: &[f64]) -> Option<()> {
    let fits = |x: f64| x.is_finite() && (kind == Kind::F64 || (x as f32).is_finite());
    x.iter().all(|&x| fits(x)).then_some(())
}

/// New arrays of `kind`.
unsafe fn give<const N: usize>(
    py: Python<'_>,
    t: &Types,
    kind: Kind,
    x: [Array<f64>; N],
) -> Option<[*mut PyObject; N]> {
    x.iter().try_for_each(|x| fit(kind, x.as_slice()))?;
    Some(x.map(|x| unsafe {
        let new = new_array(py, t, kind.type_num(), x.shape(), 0);
        if new.is_null() {
            return new;
        }
        let x = x.as_slice();
        match kind {
            Kind::F32 => {
                let out = std::slice::from_raw_parts_mut(target::<f32>(new).0, x.len());
                out.iter_mut().zip(x).for_each(|(o, &x)| *o = x as f32);
            }
            _ => std::slice::from_raw_parts_mut(target::<f64>(new).0, x.len()).copy_from_slice(x),
        }
        new
    }))
}

/// One new array.
unsafe fn one(py: Python<'_>, t: &Types, kind: Kind, x: Array<f64>) -> Output {
    unsafe { give(py, t, kind, [x]).map(|[x]| x) }
}

unsafe fn scalar(py: Python<'_>, x: f64, kind: Kind) -> Output {
    fit(kind, &[x])?;
    unsafe {
        Some(match kind {
            Kind::F32 => {
                let mut x = x as f32;
                new_scalar(py, kind.type_num(), (&raw mut x).cast())
            }
            _ => new_scalar(py, kind.type_num(), (&raw const x).cast_mut().cast()),
        })
    }
}

/// A tuple of the items, or `numpy.linalg._linalg.<name>` of them. Steals the items.
pub(crate) unsafe fn tuple(
    py: Python<'_>,
    name: Option<&str>,
    items: &[*mut PyObject],
) -> *mut PyObject {
    unsafe {
        let items: Vec<_> = items
            .iter()
            .map(|&x| Bound::from_owned_ptr_or_err(py, x))
            .collect();
        let made = (|| {
            let items = PyTuple::new(py, items.into_iter().collect::<PyResult<Vec<_>>>()?)?;
            match name {
                Some(name) => py
                    .import("numpy.linalg._linalg")?
                    .getattr(name)?
                    .call1(items),
                None => Ok(items.into_any()),
            }
        })();
        match made {
            Ok(x) => x.into_ptr(),
            Err(e) => {
                e.restore(py);
                null_mut()
            }
        }
    }
}

/// One matrix argument `a`.
unsafe fn matrix(t: &Types, a: *mut PyObject) -> Option<(Array<f64>, Kind)> {
    unsafe {
        let mut a = array(t, a)?;
        let kind = result(&[&a]);
        Some((load(&mut a, &[2])?, kind))
    }
}

/// The longer side.
fn side(a: &Array<f64>) -> usize {
    a.shape()[0].max(a.shape()[1])
}

/// `numpy.linalg.solve(a, b)`
pub unsafe fn solve(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let [a, b] = arguments([c"a", c"b"], 2, args, named)?;
        let (mut a, mut b) = (array(t, a)?, array(t, b)?);
        let kind = result(&[&a, &b]);
        let (a, b) = (load(&mut a, &[2])?, load(&mut b, &[1, 2])?);
        run(
            py,
            side(&a),
            || numers::solve(&a, &b),
            |x| one(py, t, kind, x),
        )
    }
}

/// `numpy.linalg.inv(a)`
pub unsafe fn inv(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let [a] = arguments([c"a"], 1, args, named)?;
        let (a, kind) = matrix(t, a)?;
        run(py, side(&a), || numers::inv(&a), |x| one(py, t, kind, x))
    }
}

/// `numpy.linalg.det(a)`
pub unsafe fn det(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let [a] = arguments([c"a"], 1, args, named)?;
        let (a, kind) = matrix(t, a)?;
        run(
            py,
            side(&a),
            || numers::raw::slogdet_checked(&a),
            |(sign, log, near)| {
                // As NumPy computes it. NumPy warns when it overflows.
                let x = sign * log.exp();
                (!near && x.is_finite()).then_some(())?;
                scalar(py, x, kind)
            },
        )
    }
}

/// `numpy.linalg.slogdet(a)`
pub unsafe fn slogdet(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let [a] = arguments([c"a"], 1, args, named)?;
        let (a, kind) = matrix(t, a)?;
        run(
            py,
            side(&a),
            || numers::raw::slogdet_checked(&a),
            |(sign, log, near)| {
                (!near).then_some(())?;
                let (sign, log) = (scalar(py, sign, kind)?, scalar(py, log, kind)?);
                Some(tuple(py, Some("SlogdetResult"), &[sign, log]))
            },
        )
    }
}

/// `numpy.linalg.cholesky(a, /, *, upper=False)`
pub unsafe fn cholesky(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let [a, upper] = arguments([c"a", c"upper"], 1, args, named)?;
        let upper = flag(upper)?;
        let (a, kind) = matrix(t, a)?;
        let n = a.shape()[0];
        run(
            py,
            n,
            || numers::cholesky(&a, upper),
            |l| {
                // Pivots near zero: LAPACK may find one that is not positive.
                let pivots = (0..n).map(|i| l.as_slice()[i * n + i].powi(2));
                let (low, high) =
                    pivots.fold((f64::INFINITY, 0.0f64), |(l, h), x| (l.min(x), h.max(x)));
                (low > n as f64 * f64::EPSILON * high).then_some(())?;
                one(py, t, kind, l)
            },
        )
    }
}

/// `UPLO`: true for the upper triangle.
unsafe fn upper(x: *mut PyObject) -> Option<bool> {
    unsafe {
        match () {
            _ if x.is_null() || is_text(x, &[c"L", c"l"]) => Some(false),
            _ => is_text(x, &[c"U", c"u"]).then_some(true),
        }
    }
}

/// `numpy.linalg.eigh(a, UPLO='L')`
pub unsafe fn eigh(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let [a, side_] = arguments([c"a", c"UPLO"], 2, args, named)?;
        let side_ = upper(side_)?;
        let (a, kind) = matrix(t, a)?;
        run(
            py,
            side(&a),
            || numers::eigh(&a, side_),
            |(w, v)| Some(tuple(py, Some("EighResult"), &give(py, t, kind, [w, v])?)),
        )
    }
}

/// `numpy.linalg.eigvalsh(a, UPLO='L')`
pub unsafe fn eigvalsh(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let [a, side_] = arguments([c"a", c"UPLO"], 2, args, named)?;
        let side_ = upper(side_)?;
        let (a, kind) = matrix(t, a)?;
        run(
            py,
            side(&a),
            || numers::eigvalsh(&a, side_),
            |w| one(py, t, kind, w),
        )
    }
}

/// `numpy.linalg.svd(a, full_matrices=True, compute_uv=True, hermitian=False)`
pub unsafe fn svd(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let names = [c"a", c"full_matrices", c"compute_uv", c"hermitian"];
        let [a, full, uv, hermitian] = arguments(names, 4, args, named)?;
        let given = |x: *mut PyObject| if x.is_null() { Some(true) } else { flag(x) };
        let (full, uv) = (given(full)?, given(uv)?);
        if flag(hermitian)? {
            return None;
        }
        let (a, kind) = matrix(t, a)?;
        if !uv {
            return run(
                py,
                side(&a),
                || numers::svdvals(&a),
                |s| one(py, t, kind, s),
            );
        }
        run(
            py,
            side(&a),
            || numers::svd(&a, full),
            |(u, s, vh)| {
                Some(tuple(
                    py,
                    Some("SVDResult"),
                    &give(py, t, kind, [u, s, vh])?,
                ))
            },
        )
    }
}

/// `numpy.linalg.svdvals(x, /)`
pub unsafe fn svdvals(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let [a] = arguments([c"x"], 1, args, named)?;
        let (a, kind) = matrix(t, a)?;
        run(
            py,
            side(&a),
            || numers::svdvals(&a),
            |s| one(py, t, kind, s),
        )
    }
}

/// `numpy.linalg.qr(a, mode='reduced')`
pub unsafe fn qr(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let [a, mode] = arguments([c"a", c"mode"], 2, args, named)?;
        let (complete, only_r) = match () {
            _ if mode.is_null() || is_text(mode, &[c"reduced"]) => (false, false),
            _ if is_text(mode, &[c"complete"]) => (true, false),
            _ => (false, is_text(mode, &[c"r"]).then_some(true)?),
        };
        let (a, kind) = matrix(t, a)?;
        run(
            py,
            side(&a),
            || numers::qr(&a, complete),
            |(q, r)| match only_r {
                true => one(py, t, kind, r),
                false => Some(tuple(py, Some("QRResult"), &give(py, t, kind, [q, r])?)),
            },
        )
    }
}

/// A float that NumPy would take as it is, or `default` if not given.
unsafe fn real(x: *mut PyObject, default: f64) -> Option<f64> {
    unsafe {
        match () {
            _ if x.is_null() || x == ffi::Py_None() => Some(default),
            _ if ffi::PyFloat_CheckExact(x) != 0 => Some(ffi::PyFloat_AsDouble(x)),
            _ => None,
        }
    }
}

/// `numpy.linalg.lstsq(a, b, rcond=None)`
pub unsafe fn lstsq(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let [a, b, rcond] = arguments([c"a", c"b", c"rcond"], 3, args, named)?;
        let (mut a, mut b) = (array(t, a)?, array(t, b)?);
        let kind = result(&[&a, &b]);
        let (a, b) = (load(&mut a, &[2])?, load(&mut b, &[1, 2])?);
        let rcond = real(rcond, f64::EPSILON * side(&a) as f64).filter(|&r| r >= 0.0)?;
        run(
            py,
            side(&a),
            || numers::lstsq(&a, &b, Some(rcond)),
            |fit| {
                let mut rank = i32::try_from(fit.rank).ok()?;
                let [x, residuals, s] = give(py, t, kind, [fit.x, fit.residuals, fit.s])?;
                let rank = new_scalar(py, Kind::I32.type_num(), (&raw mut rank).cast());
                Some(tuple(py, None, &[x, residuals, rank, s]))
            },
        )
    }
}

/// `numpy.linalg.pinv(a, rcond=None, hermitian=False, *, rtol=<no value>)`
pub unsafe fn pinv(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let names = [c"a", c"rcond", c"hermitian", c"rtol"];
        let [a, rcond, hermitian, rtol] = arguments(names, 3, args, named)?;
        if flag(hermitian)? || !rtol.is_null() {
            return None;
        }
        let rcond = real(rcond, 1e-15)?;
        let (a, kind) = matrix(t, a)?;
        // NumPy casts the singular values to float32 on the way, which may overflow. None
        // exceeds the length of the matrix as a vector.
        let length = a.as_slice().iter().map(|x| x * x).sum::<f64>().sqrt();
        fit(kind, &[length])?;
        run(
            py,
            side(&a),
            || numers::pinv(&a, rcond),
            |x| one(py, t, kind, x),
        )
    }
}

/// `numpy.linalg.matrix_rank(A, tol=None, hermitian=False, *, rtol=None)`
pub unsafe fn matrix_rank(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe {
        let names = [c"A", c"tol", c"hermitian", c"rtol"];
        let [a, tol, hermitian, rtol] = arguments(names, 3, args, named)?;
        let none = |x: *mut PyObject| x.is_null() || x == ffi::Py_None();
        if flag(hermitian)? || !none(tol) || !none(rtol) {
            return None;
        }
        let (a, kind) = matrix(t, a)?;
        let n = side(&a);
        run(
            py,
            n,
            || numers::svdvals(&a),
            |s| {
                // In the type of the result, as NumPy compares. It casts them first.
                let s = s.as_slice();
                fit(kind, s)?;
                let mut rank = match kind {
                    Kind::F32 => {
                        let s: Vec<f32> = s.iter().map(|&x| x as f32).collect();
                        let tol = s.iter().copied().fold(0.0, f32::max) * (n as f32 * f32::EPSILON);
                        s.iter().filter(|&&x| x > tol).count()
                    }
                    _ => {
                        let tol = s.iter().copied().fold(0.0, f64::max) * (n as f64 * f64::EPSILON);
                        s.iter().filter(|&&x| x > tol).count()
                    }
                } as i64;
                Some(new_scalar(
                    py,
                    Kind::POSITION.type_num(),
                    (&raw mut rank).cast(),
                ))
            },
        )
    }
}
