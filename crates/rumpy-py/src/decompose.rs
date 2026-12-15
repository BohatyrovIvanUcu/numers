//! `numpy.linalg.solve`, `inv`, `det` and the decompositions. NumPy computes them in float64
//! and gives float32 back only if every input is float32; so do we.

use std::ffi::CStr;
use std::ptr::null_mut;

use pyo3::ffi::{self, PyObject};
use pyo3::prelude::*;
use rumpy::{Array, Error};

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

/// Runs `f` with other Python threads free to run if it is a lot of work. Raises
/// `LinAlgError` as NumPy does, or leaves the other errors to NumPy.
unsafe fn run<R>(
    py: Python<'_>,
    n: usize,
    f: impl FnOnce() -> rumpy::Result<R>,
    give: impl FnOnce(R) -> Output,
) -> Output {
    let mut r = None;
    unsafe { watched(py, Kind::Bool, n.saturating_pow(3), || r = Some(f())) };
    let message: &CStr = match r? {
        Ok(r) => return give(r),
        Err(Error::Singular) => c"Singular matrix",
        Err(Error::NotPositiveDefinite) => c"Matrix is not positive definite",
        Err(_) => return None,
    };
    match py
        .import("numpy.linalg")
        .and_then(|m| m.getattr("LinAlgError"))
    {
        Ok(e) => unsafe { ffi::PyErr_SetString(e.as_ptr(), message.as_ptr()) },
        Err(e) => e.restore(py),
    }
    Some(null_mut())
}

/// `None` if a value does not fit in float32: NumPy warns about that.
fn fit(kind: Kind, x: &[f64]) -> Option<()> {
    (kind == Kind::F64 || x.iter().all(|&x| (x as f32).is_finite() || !x.is_finite())).then_some(())
}

unsafe fn give(py: Python<'_>, t: &Types, x: Array<f64>, kind: Kind) -> *mut PyObject {
    unsafe {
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
    }
}

unsafe fn scalar(py: Python<'_>, x: f64, kind: Kind) -> *mut PyObject {
    unsafe {
        match kind {
            Kind::F32 => {
                let mut x = x as f32;
                new_scalar(py, kind.type_num(), (&raw mut x).cast())
            }
            _ => new_scalar(py, kind.type_num(), (&raw const x).cast_mut().cast()),
        }
    }
}

/// `numpy.linalg._linalg.<name>(items)`, which steals the items.
unsafe fn named_tuple(py: Python<'_>, name: &str, items: &[*mut PyObject]) -> *mut PyObject {
    unsafe {
        let items: Vec<_> = items
            .iter()
            .map(|&x| Bound::from_owned_ptr_or_err(py, x))
            .collect();
        let made = (|| {
            let items = items.into_iter().collect::<PyResult<Vec<_>>>()?;
            let class = py.import("numpy.linalg._linalg")?.getattr(name)?;
            class.call1(pyo3::types::PyTuple::new(py, items)?)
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

/// `numpy.linalg.solve(a, b)`
pub unsafe fn solve(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let [a, b] = arguments([c"a", c"b"], 2, args, named)?;
        let (mut a, mut b) = (array(t, a)?, array(t, b)?);
        let kind = result(&[&a, &b]);
        let (a, b) = (load(&mut a, &[2])?, load(&mut b, &[1, 2])?);
        run(
            py,
            a.shape()[0],
            || rumpy::solve(&a, &b),
            |x| {
                fit(kind, x.as_slice())?;
                Some(give(py, t, x, kind))
            },
        )
    }
}

/// `numpy.linalg.inv(a)`
pub unsafe fn inv(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let [a] = arguments([c"a"], 1, args, named)?;
        let (a, kind) = matrix(t, a)?;
        run(
            py,
            a.shape()[0],
            || rumpy::inv(&a),
            |x| {
                fit(kind, x.as_slice())?;
                Some(give(py, t, x, kind))
            },
        )
    }
}

/// `numpy.linalg.det(a)`
pub unsafe fn det(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let [a] = arguments([c"a"], 1, args, named)?;
        let (a, kind) = matrix(t, a)?;
        run(
            py,
            a.shape()[0],
            || rumpy::det(&a),
            |x| {
                // NumPy warns when it overflows.
                (x.is_finite() && fit(kind, &[x]).is_some()).then(|| scalar(py, x, kind))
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
            a.shape()[0],
            || rumpy::slogdet(&a),
            |(sign, log)| {
                Some(named_tuple(
                    py,
                    "SlogdetResult",
                    &[scalar(py, sign, kind), scalar(py, log, kind)],
                ))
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
        run(
            py,
            a.shape()[0],
            || rumpy::cholesky(&a, upper),
            |x| {
                fit(kind, x.as_slice())?;
                Some(give(py, t, x, kind))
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
        let [a, side] = arguments([c"a", c"UPLO"], 2, args, named)?;
        let side = upper(side)?;
        let (a, kind) = matrix(t, a)?;
        run(
            py,
            a.shape()[0],
            || rumpy::eigh(&a, side),
            |(w, v)| {
                fit(kind, v.as_slice())?;
                Some(named_tuple(
                    py,
                    "EighResult",
                    &[give(py, t, w, kind), give(py, t, v, kind)],
                ))
            },
        )
    }
}

/// `numpy.linalg.eigvalsh(a, UPLO='L')`
pub unsafe fn eigvalsh(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let [a, side] = arguments([c"a", c"UPLO"], 2, args, named)?;
        let side = upper(side)?;
        let (a, kind) = matrix(t, a)?;
        run(
            py,
            a.shape()[0],
            || rumpy::eigvalsh(&a, side),
            |w| Some(give(py, t, w, kind)),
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
        let n = a.shape()[0].max(a.shape()[1]);
        if !uv {
            return run(py, n, || rumpy::svdvals(&a), |s| Some(give(py, t, s, kind)));
        }
        run(
            py,
            n,
            || rumpy::svd(&a, full),
            |(u, s, vh)| {
                let parts = [
                    give(py, t, u, kind),
                    give(py, t, s, kind),
                    give(py, t, vh, kind),
                ];
                Some(named_tuple(py, "SVDResult", &parts))
            },
        )
    }
}

/// `numpy.linalg.svdvals(x, /)`
pub unsafe fn svdvals(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let [a] = arguments([c"x"], 1, args, named)?;
        let (a, kind) = matrix(t, a)?;
        let n = a.shape()[0].max(a.shape()[1]);
        run(py, n, || rumpy::svdvals(&a), |s| Some(give(py, t, s, kind)))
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
        let n = a.shape()[0].max(a.shape()[1]);
        run(
            py,
            n,
            || rumpy::qr(&a, complete),
            |(q, r)| {
                fit(kind, r.as_slice())?;
                if only_r {
                    return Some(give(py, t, r, kind));
                }
                Some(named_tuple(
                    py,
                    "QRResult",
                    &[give(py, t, q, kind), give(py, t, r, kind)],
                ))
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
        let [m, n] = [a.shape()[0], a.shape()[1]];
        let rcond = real(rcond, f64::EPSILON * m.max(n) as f64).filter(|&r| r >= 0.0)?;
        run(
            py,
            m.max(n),
            || rumpy::lstsq(&a, &b, Some(rcond)),
            |fit_| {
                fit(kind, fit_.x.as_slice())?;
                let mut rank = i32::try_from(fit_.rank).ok()?;
                let rank = new_scalar(py, Kind::I32.type_num(), (&raw mut rank).cast());
                let parts = [
                    give(py, t, fit_.x, kind),
                    give(py, t, fit_.residuals, kind),
                    rank,
                    give(py, t, fit_.s, kind),
                ];
                let parts: Vec<_> = parts
                    .iter()
                    .map(|&x| Bound::from_owned_ptr_or_err(py, x))
                    .collect();
                Some(
                    match parts
                        .into_iter()
                        .collect::<PyResult<Vec<_>>>()
                        .and_then(|x| pyo3::types::PyTuple::new(py, x))
                    {
                        Ok(x) => x.into_ptr(),
                        Err(e) => {
                            e.restore(py);
                            null_mut()
                        }
                    },
                )
            },
        )
    }
}

/// `numpy.linalg.pinv(a, rcond=None, hermitian=False, *, rtol=<no value>)`
pub unsafe fn pinv(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let [a, rcond, hermitian, rtol] =
            arguments([c"a", c"rcond", c"hermitian", c"rtol"], 3, args, named)?;
        if flag(hermitian)? || !rtol.is_null() {
            return None;
        }
        let rcond = real(rcond, 1e-15)?;
        let (a, kind) = matrix(t, a)?;
        let n = a.shape()[0].max(a.shape()[1]);
        run(
            py,
            n,
            || rumpy::pinv(&a, rcond),
            |x| {
                fit(kind, x.as_slice())?;
                Some(give(py, t, x, kind))
            },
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
        let side = a.shape()[0].max(a.shape()[1]);
        run(
            py,
            side,
            || rumpy::svdvals(&a),
            |s| {
                // In the type of the result, as NumPy compares.
                let s = s.as_slice();
                let mut rank = match kind {
                    Kind::F32 => {
                        let s: Vec<f32> = s.iter().map(|&x| x as f32).collect();
                        let tol =
                            s.iter().copied().fold(0.0, f32::max) * (side as f32 * f32::EPSILON);
                        s.iter().filter(|&&x| x > tol).count()
                    }
                    _ => {
                        let tol =
                            s.iter().copied().fold(0.0, f64::max) * (side as f64 * f64::EPSILON);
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
