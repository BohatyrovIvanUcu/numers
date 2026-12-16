//! Python bindings for the 18 `numpy.fft` functions:
//! `fft`, `ifft`, `fft2`, `ifft2`, `fftn`, `ifftn`, `rfft`, `irfft`, `rfft2`, `irfft2`,
//! `rfftn`, `irfftn`, `hfft`, `ihfft`, `fftfreq`, `rfftfreq`, `fftshift`, `ifftshift`.

use std::ffi::c_int;

use numers::complex_dyn::{self as fft_dyn, FftKind};
use numers::raw::{
    fft_1d_c2c_raw, fft_1d_r2c_raw, fftfreq_raw, fftn_c2c_raw, fftn_r2c_raw, fftshift_raw,
    irfft_1d_c2r_raw, irfft_1d_r2r_raw, irfftn_c2r_raw, irfftn_r2r_raw, rfft_1d_raw, rfftfreq_raw,
    rfftn_raw,
};
use numers::{Complex, MAX_NDIM, Norm};
use numpy::npyffi::NPY_TYPES;
use pyo3::ffi::{self, PyObject};
use pyo3::prelude::*;

use crate::array::{Types, fields};
use crate::complex_fn::{ComplexArray, ComplexKind, dyn_operand, run, to_py};
use crate::function::{Named, arguments};
use crate::operand::{Kind, Operand};
use crate::reduce::integer;
use crate::sort::{is_text, items, none_is_null, position, target};
use crate::ufunc::{DETACH_FROM, memory_order, new_array};

type Output = Option<*mut PyObject>;

enum InputArray {
    Real(Operand),
    Complex(ComplexArray),
}

impl InputArray {
    unsafe fn from_py(t: &Types, obj: *mut PyObject) -> Option<Self> {
        if obj.is_null() {
            return None;
        }
        unsafe {
            if let Some(c) = ComplexArray::from_py(t, obj) {
                return (c.ndim > 0).then_some(InputArray::Complex(c));
            }
            let op = Operand::from_array(fields(t, obj)?)?;
            (op.ndim > 0).then_some(InputArray::Real(op))
        }
    }

    fn ndim(&self) -> usize {
        match self {
            InputArray::Real(op) => op.ndim,
            InputArray::Complex(c) => c.ndim,
        }
    }

    fn shape(&self) -> &[usize] {
        match self {
            InputArray::Real(op) => op.shape(),
            InputArray::Complex(c) => c.shape(),
        }
    }

    fn type_num(&self) -> c_int {
        match self {
            InputArray::Real(op) => op.type_num,
            InputArray::Complex(c) => c.type_num,
        }
    }

    fn elem_size(&self) -> usize {
        match self {
            InputArray::Real(op) => op.kind.size(),
            InputArray::Complex(c) => c.kind.elem_size(),
        }
    }

    fn data(&self) -> *const u8 {
        match self {
            InputArray::Real(op) => op.data(),
            InputArray::Complex(c) => c.data,
        }
    }

    fn strides_bytes(&self) -> &[isize] {
        match self {
            InputArray::Real(op) => &op.strides[..op.ndim],
            InputArray::Complex(c) => &c.strides_bytes[..c.ndim],
        }
    }

    fn order(&self) -> c_int {
        memory_order(self.shape(), &[self.strides_bytes()]).unwrap_or(0)
    }

    fn is_f32_precision(&self) -> bool {
        match self {
            InputArray::Real(op) => op.kind == Kind::F32,
            InputArray::Complex(c) => c.kind == ComplexKind::C64,
        }
    }
}

unsafe fn parse_norm(obj: *mut PyObject) -> Option<Norm> {
    let obj = none_is_null(obj);
    if obj.is_null() {
        return Some(Norm::Backward);
    }
    unsafe {
        if is_text(obj, &[c"backward"]) {
            Some(Norm::Backward)
        } else if is_text(obj, &[c"ortho"]) {
            Some(Norm::Ortho)
        } else if is_text(obj, &[c"forward"]) {
            Some(Norm::Forward)
        } else {
            None
        }
    }
}

unsafe fn float_arg(x: *mut PyObject) -> Option<f64> {
    unsafe {
        if ffi::PyFloat_CheckExact(x) != 0 {
            return Some(ffi::PyFloat_AsDouble(x));
        }
        if ffi::PyLong_CheckExact(x) != 0 {
            let mut overflow = 0;
            let v = ffi::PyLong_AsLongLongAndOverflow(x, &mut overflow);
            return (overflow == 0).then_some(v as f64);
        }
        None
    }
}

/// `n` (by default `default` of the length along the axis) and the axis of a 1-d transform of an
/// array of `shape`.
unsafe fn n_and_axis(
    shape: &[usize],
    n_obj: *mut PyObject,
    axis_obj: *mut PyObject,
    default: impl Fn(usize) -> Option<usize>,
) -> Option<(usize, usize)> {
    unsafe {
        let ax = if axis_obj.is_null() {
            -1
        } else {
            integer(axis_obj)?
        };
        let axis = position(ax, shape.len())?;
        let n = if none_is_null(n_obj).is_null() {
            default(shape[axis])?
        } else {
            usize::try_from(integer(n_obj)?).ok()?
        };
        Some((n, axis))
    }
}

/// Computes `fft` / `ifft` along one axis.
unsafe fn fft_1d(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
    inverse: bool,
) -> Output {
    unsafe {
        let [a_obj, n_obj, axis_obj, norm_obj, out_obj] =
            arguments([c"a", c"n", c"axis", c"norm", c"out"], 5, args, named)?;
        if !none_is_null(out_obj).is_null() {
            return None;
        }
        if t.native {
            let (a, _) = dyn_operand(py, a_obj)?;
            let norm = parse_norm(norm_obj)?;
            let (n, axis) = n_and_axis(a.shape(), n_obj, axis_obj, Some)?;
            let res = run(py, a.len(), || fft_dyn::fft(&a, n, axis, inverse, norm)).ok()?;
            return Some(to_py(py, res, None, false));
        }
        let mut inp = InputArray::from_py(t, a_obj)?;
        let norm = parse_norm(norm_obj)?;
        let ax_raw = if axis_obj.is_null() {
            -1
        } else {
            integer(axis_obj)?
        };
        let axis = position(ax_raw, inp.ndim())?;
        let in_shape = inp.shape().to_vec();
        let n = if none_is_null(n_obj).is_null() {
            in_shape[axis]
        } else {
            usize::try_from(integer(n_obj)?).ok()?
        };
        if n == 0 {
            return None;
        }
        let f32_prec = inp.is_f32_precision();
        let order = inp.order();
        let mut out_shape = in_shape.clone();
        out_shape[axis] = n;
        let out_type = if f32_prec {
            NPY_TYPES::NPY_CFLOAT as c_int
        } else {
            NPY_TYPES::NPY_CDOUBLE as c_int
        };
        if let InputArray::Real(ref mut op) = inp {
            let float_kind = if f32_prec { Kind::F32 } else { Kind::F64 };
            op.convert(float_kind);
        }
        let new = new_array(py, t, out_type, &out_shape, order);
        if new.is_null() {
            return Some(new);
        }
        let ndim = out_shape.len();
        let large = out_shape.iter().product::<usize>() * (n.ilog2() as usize + 1) >= DETACH_FROM;
        let thread = large.then(|| ffi::PyEval_SaveThread());
        match (inp, f32_prec) {
            (InputArray::Complex(c), true) => {
                let sa = c.elements();
                let (out, so) = target::<Complex<f32>>(new);
                fft_1d_c2c_raw::<f32>(
                    &in_shape,
                    c.data.cast(),
                    &sa[..ndim],
                    &out_shape,
                    out,
                    &so[..ndim],
                    axis,
                    n,
                    inverse,
                    norm,
                );
            }
            (InputArray::Complex(c), false) => {
                let sa = c.elements();
                let (out, so) = target::<Complex<f64>>(new);
                fft_1d_c2c_raw::<f64>(
                    &in_shape,
                    c.data.cast(),
                    &sa[..ndim],
                    &out_shape,
                    out,
                    &so[..ndim],
                    axis,
                    n,
                    inverse,
                    norm,
                );
            }
            (InputArray::Real(op), true) => {
                let sa = op.elements(&in_shape);
                let (out, so) = target::<Complex<f32>>(new);
                fft_1d_r2c_raw::<f32>(
                    &in_shape,
                    op.data().cast(),
                    &sa[..ndim],
                    &out_shape,
                    out,
                    &so[..ndim],
                    axis,
                    n,
                    inverse,
                    norm,
                );
            }
            (InputArray::Real(op), false) => {
                let sa = op.elements(&in_shape);
                let (out, so) = target::<Complex<f64>>(new);
                fft_1d_r2c_raw::<f64>(
                    &in_shape,
                    op.data().cast(),
                    &sa[..ndim],
                    &out_shape,
                    out,
                    &so[..ndim],
                    axis,
                    n,
                    inverse,
                    norm,
                );
            }
        }
        if let Some(thread) = thread {
            ffi::PyEval_RestoreThread(thread);
        }
        Some(new)
    }
}

/// Computes `rfft` (when `hermitian_inv` is `false`) or `ihfft` (when `hermitian_inv` is `true`).
unsafe fn rfft_1d(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
    hermitian_inv: bool,
) -> Output {
    unsafe {
        let [a_obj, n_obj, axis_obj, norm_obj, out_obj] =
            arguments([c"a", c"n", c"axis", c"norm", c"out"], 5, args, named)?;
        if !none_is_null(out_obj).is_null() {
            return None;
        }
        if t.native {
            let (a, _) = dyn_operand(py, a_obj)?;
            let norm = parse_norm(norm_obj)?;
            let (n, axis) = n_and_axis(a.shape(), n_obj, axis_obj, Some)?;
            let res = run(py, a.len(), || {
                fft_dyn::rfft(&a, n, axis, norm, hermitian_inv)
            });
            return Some(to_py(py, res.ok()?, None, false));
        }
        let inp = InputArray::from_py(t, a_obj)?;
        let InputArray::Real(mut op) = inp else {
            return None; // rfft/ihfft reject complex inputs (NumPy raises TypeError)
        };
        let mut norm = parse_norm(norm_obj)?;
        if hermitian_inv {
            norm = norm.swap();
        }
        let ax_raw = if axis_obj.is_null() {
            -1
        } else {
            integer(axis_obj)?
        };
        let axis = position(ax_raw, op.ndim)?;
        let in_shape = op.shape().to_vec();
        let n = if none_is_null(n_obj).is_null() {
            in_shape[axis]
        } else {
            usize::try_from(integer(n_obj)?).ok()?
        };
        if n == 0 {
            return None;
        }
        let f32_prec = op.kind == Kind::F32;
        let order = memory_order(&in_shape, &[&op.strides[..op.ndim]]).unwrap_or(0);
        let float_kind = if f32_prec { Kind::F32 } else { Kind::F64 };
        op.convert(float_kind);
        let mut out_shape = in_shape.clone();
        out_shape[axis] = n / 2 + 1;
        let out_type = if f32_prec {
            NPY_TYPES::NPY_CFLOAT as c_int
        } else {
            NPY_TYPES::NPY_CDOUBLE as c_int
        };
        let new = new_array(py, t, out_type, &out_shape, order);
        if new.is_null() {
            return Some(new);
        }
        let ndim = out_shape.len();
        let sa = op.elements(&in_shape);
        let large = out_shape.iter().product::<usize>() * (n.ilog2() as usize + 1) >= DETACH_FROM;
        let thread = large.then(|| ffi::PyEval_SaveThread());
        if f32_prec {
            let (out, so) = target::<Complex<f32>>(new);
            rfft_1d_raw::<f32>(
                &in_shape,
                op.data().cast(),
                &sa[..ndim],
                &out_shape,
                out,
                &so[..ndim],
                axis,
                n,
                norm,
                hermitian_inv,
            );
        } else {
            let (out, so) = target::<Complex<f64>>(new);
            rfft_1d_raw::<f64>(
                &in_shape,
                op.data().cast(),
                &sa[..ndim],
                &out_shape,
                out,
                &so[..ndim],
                axis,
                n,
                norm,
                hermitian_inv,
            );
        }
        if let Some(thread) = thread {
            ffi::PyEval_RestoreThread(thread);
        }
        Some(new)
    }
}

/// Computes `irfft` (when `hermitian_fwd` is `false`) or `hfft` (when `hermitian_fwd` is `true`).
unsafe fn irfft_1d(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
    hermitian_fwd: bool,
) -> Output {
    unsafe {
        let [a_obj, n_obj, axis_obj, norm_obj, out_obj] =
            arguments([c"a", c"n", c"axis", c"norm", c"out"], 5, args, named)?;
        if !none_is_null(out_obj).is_null() {
            return None;
        }
        if t.native {
            let (a, _) = dyn_operand(py, a_obj)?;
            let norm = parse_norm(norm_obj)?;
            let twice = |len: usize| len.checked_sub(1)?.checked_mul(2);
            let (n, axis) = n_and_axis(a.shape(), n_obj, axis_obj, twice)?;
            let res = run(py, a.len(), || {
                fft_dyn::irfft(&a, n, axis, norm, hermitian_fwd)
            });
            return Some(to_py(py, res.ok()?, None, false));
        }
        let mut inp = InputArray::from_py(t, a_obj)?;
        let mut norm = parse_norm(norm_obj)?;
        if hermitian_fwd {
            norm = norm.swap();
        }
        let ax_raw = if axis_obj.is_null() {
            -1
        } else {
            integer(axis_obj)?
        };
        let axis = position(ax_raw, inp.ndim())?;
        let in_shape = inp.shape().to_vec();
        let n = if none_is_null(n_obj).is_null() {
            in_shape[axis].checked_sub(1)?.checked_mul(2)?
        } else {
            usize::try_from(integer(n_obj)?).ok()?
        };
        if n == 0 || in_shape[axis] == 0 {
            return None;
        }
        let f32_prec = inp.is_f32_precision();
        let order = inp.order();
        let out_type = if f32_prec {
            Kind::F32.type_num()
        } else {
            Kind::F64.type_num()
        };
        if let InputArray::Real(ref mut op) = inp {
            let float_kind = if f32_prec { Kind::F32 } else { Kind::F64 };
            op.convert(float_kind);
        }
        let mut out_shape = in_shape.clone();
        out_shape[axis] = n;
        let new = new_array(py, t, out_type, &out_shape, order);
        if new.is_null() {
            return Some(new);
        }
        let ndim = out_shape.len();
        let large = out_shape.iter().product::<usize>() * (n.ilog2() as usize + 1) >= DETACH_FROM;
        let thread = large.then(|| ffi::PyEval_SaveThread());
        match (inp, f32_prec) {
            (InputArray::Complex(c), true) => {
                let sa = c.elements();
                let (out, so) = target::<f32>(new);
                irfft_1d_c2r_raw::<f32>(
                    &in_shape,
                    c.data.cast(),
                    &sa[..ndim],
                    &out_shape,
                    out,
                    &so[..ndim],
                    axis,
                    n,
                    norm,
                    hermitian_fwd,
                );
            }
            (InputArray::Complex(c), false) => {
                let sa = c.elements();
                let (out, so) = target::<f64>(new);
                irfft_1d_c2r_raw::<f64>(
                    &in_shape,
                    c.data.cast(),
                    &sa[..ndim],
                    &out_shape,
                    out,
                    &so[..ndim],
                    axis,
                    n,
                    norm,
                    hermitian_fwd,
                );
            }
            (InputArray::Real(op), true) => {
                let sa = op.elements(&in_shape);
                let (out, so) = target::<f32>(new);
                irfft_1d_r2r_raw::<f32>(
                    &in_shape,
                    op.data().cast(),
                    &sa[..ndim],
                    &out_shape,
                    out,
                    &so[..ndim],
                    axis,
                    n,
                    norm,
                    hermitian_fwd,
                );
            }
            (InputArray::Real(op), false) => {
                let sa = op.elements(&in_shape);
                let (out, so) = target::<f64>(new);
                irfft_1d_r2r_raw::<f64>(
                    &in_shape,
                    op.data().cast(),
                    &sa[..ndim],
                    &out_shape,
                    out,
                    &so[..ndim],
                    axis,
                    n,
                    norm,
                    hermitian_fwd,
                );
            }
        }
        if let Some(thread) = thread {
            ffi::PyEval_RestoreThread(thread);
        }
        Some(new)
    }
}

unsafe fn parse_nd_args(
    in_shape: &[usize],
    s_obj: *mut PyObject,
    axes_obj: *mut PyObject,
    is_2d: bool,
    invreal: bool,
) -> Option<(Vec<usize>, Vec<usize>)> {
    let ndim = in_shape.len();
    unsafe {
        let s_none = none_is_null(s_obj).is_null();
        let axes_none = none_is_null(axes_obj).is_null();
        // NumPy 2.0 emits a DeprecationWarning when `s` is given with `axes=None`.
        if !s_none && axes_none && !is_2d {
            return None;
        }
        let axes: Vec<usize> = if axes_none {
            if is_2d {
                vec![position(-2, ndim)?, position(-1, ndim)?]
            } else {
                (0..ndim).collect()
            }
        } else {
            let mut out = Vec::new();
            for item in items(axes_obj)? {
                out.push(position(integer(item)?, ndim)?);
            }
            out
        };
        if axes.is_empty() {
            return None;
        }
        let mut s: Vec<usize> = if s_none {
            axes.iter().map(|&ax| in_shape[ax]).collect()
        } else {
            let list = items(s_obj)?;
            if list.len() != axes.len() {
                return None;
            }
            let mut out = Vec::with_capacity(list.len());
            for (item, &ax) in list.into_iter().zip(&axes) {
                let v = integer(item)?;
                if v == -1 {
                    out.push(in_shape[ax]);
                } else if v >= 1 {
                    out.push(v as usize);
                } else {
                    return None;
                }
            }
            out
        };
        if invreal && s_none {
            let last = s.len() - 1;
            if in_shape[axes[last]] == 0 {
                return None;
            }
            s[last] = (in_shape[axes[last]] - 1) * 2;
        }
        if s.contains(&0) {
            return None;
        }
        if invreal && axes.iter().any(|&ax| in_shape[ax] == 0) {
            return None;
        }
        Some((s, axes))
    }
}

#[derive(Clone, Copy)]
enum NdMode {
    Fft,
    Ifft,
    Rfft,
    Irfft,
}

unsafe fn fft_nd(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
    is_2d: bool,
    mode: NdMode,
) -> Output {
    unsafe {
        let [a_obj, s_obj, axes_obj, norm_obj, out_obj] =
            arguments([c"a", c"s", c"axes", c"norm", c"out"], 5, args, named)?;
        if !none_is_null(out_obj).is_null() {
            return None;
        }
        if t.native {
            let (a, _) = dyn_operand(py, a_obj)?;
            if a.ndim() == 0 {
                return None;
            }
            let norm = parse_norm(norm_obj)?;
            let inverse_real = matches!(mode, NdMode::Irfft);
            let (s, axes) = parse_nd_args(a.shape(), s_obj, axes_obj, is_2d, inverse_real)?;
            let kind = match mode {
                NdMode::Fft => FftKind::Fft,
                NdMode::Ifft => FftKind::Ifft,
                NdMode::Rfft => FftKind::Rfft,
                NdMode::Irfft => FftKind::Irfft,
            };
            let res = run(py, a.len(), || fft_dyn::fftn(&a, &s, &axes, kind, norm)).ok()?;
            return Some(to_py(py, res, None, false));
        }
        let mut inp = InputArray::from_py(t, a_obj)?;
        if matches!(mode, NdMode::Rfft) && matches!(inp, InputArray::Complex(_)) {
            return None;
        }
        let norm = parse_norm(norm_obj)?;
        let in_shape = inp.shape().to_vec();
        let (s, axes) = parse_nd_args(
            &in_shape,
            s_obj,
            axes_obj,
            is_2d,
            matches!(mode, NdMode::Irfft),
        )?;
        let f32_prec = inp.is_f32_precision();
        let order = inp.order();
        if let InputArray::Real(ref mut op) = inp {
            let float_kind = if f32_prec { Kind::F32 } else { Kind::F64 };
            op.convert(float_kind);
        }

        let k = axes.len();
        let mut out_shape = in_shape.clone();
        match mode {
            NdMode::Fft | NdMode::Ifft => {
                for (&ax, &n) in axes.iter().zip(&s).rev() {
                    out_shape[ax] = n;
                }
            }
            NdMode::Rfft => {
                out_shape[axes[k - 1]] = s[k - 1] / 2 + 1;
                for i in (0..k - 1).rev() {
                    out_shape[axes[i]] = s[i];
                }
            }
            NdMode::Irfft => {
                for (&ax, &n) in axes.iter().zip(&s) {
                    out_shape[ax] = n;
                }
            }
        }
        let out_type = match (mode, f32_prec) {
            (NdMode::Irfft, true) => Kind::F32.type_num(),
            (NdMode::Irfft, false) => Kind::F64.type_num(),
            (_, true) => NPY_TYPES::NPY_CFLOAT as c_int,
            (_, false) => NPY_TYPES::NPY_CDOUBLE as c_int,
        };
        let new = new_array(py, t, out_type, &out_shape, order);
        if new.is_null() {
            return Some(new);
        }
        let ndim = out_shape.len();
        let total: usize = out_shape.iter().product();
        let large = total >= DETACH_FROM;
        let thread = large.then(|| ffi::PyEval_SaveThread());

        match (mode, inp, f32_prec) {
            (NdMode::Fft | NdMode::Ifft, InputArray::Complex(c), true) => {
                let sa = c.elements();
                let (out, so) = target::<Complex<f32>>(new);
                fftn_c2c_raw::<f32>(
                    &in_shape,
                    c.data.cast(),
                    &sa[..ndim],
                    &out_shape,
                    out,
                    &so[..ndim],
                    &axes,
                    &s,
                    matches!(mode, NdMode::Ifft),
                    norm,
                );
            }
            (NdMode::Fft | NdMode::Ifft, InputArray::Complex(c), false) => {
                let sa = c.elements();
                let (out, so) = target::<Complex<f64>>(new);
                fftn_c2c_raw::<f64>(
                    &in_shape,
                    c.data.cast(),
                    &sa[..ndim],
                    &out_shape,
                    out,
                    &so[..ndim],
                    &axes,
                    &s,
                    matches!(mode, NdMode::Ifft),
                    norm,
                );
            }
            (NdMode::Fft | NdMode::Ifft, InputArray::Real(op), true) => {
                let sa = op.elements(&in_shape);
                let (out, so) = target::<Complex<f32>>(new);
                fftn_r2c_raw::<f32>(
                    &in_shape,
                    op.data().cast(),
                    &sa[..ndim],
                    &out_shape,
                    out,
                    &so[..ndim],
                    &axes,
                    &s,
                    matches!(mode, NdMode::Ifft),
                    norm,
                );
            }
            (NdMode::Fft | NdMode::Ifft, InputArray::Real(op), false) => {
                let sa = op.elements(&in_shape);
                let (out, so) = target::<Complex<f64>>(new);
                fftn_r2c_raw::<f64>(
                    &in_shape,
                    op.data().cast(),
                    &sa[..ndim],
                    &out_shape,
                    out,
                    &so[..ndim],
                    &axes,
                    &s,
                    matches!(mode, NdMode::Ifft),
                    norm,
                );
            }
            (NdMode::Rfft, InputArray::Real(op), true) => {
                let sa = op.elements(&in_shape);
                let (out, so) = target::<Complex<f32>>(new);
                rfftn_raw::<f32>(
                    &in_shape,
                    op.data().cast(),
                    &sa[..ndim],
                    &out_shape,
                    out,
                    &so[..ndim],
                    &axes,
                    &s,
                    norm,
                );
            }
            (NdMode::Rfft, InputArray::Real(op), false) => {
                let sa = op.elements(&in_shape);
                let (out, so) = target::<Complex<f64>>(new);
                rfftn_raw::<f64>(
                    &in_shape,
                    op.data().cast(),
                    &sa[..ndim],
                    &out_shape,
                    out,
                    &so[..ndim],
                    &axes,
                    &s,
                    norm,
                );
            }
            (NdMode::Rfft, InputArray::Complex(_), _) => unreachable!(),
            (NdMode::Irfft, InputArray::Complex(c), true) => {
                let sa = c.elements();
                let (out, so) = target::<f32>(new);
                irfftn_c2r_raw::<f32>(
                    &in_shape,
                    c.data.cast(),
                    &sa[..ndim],
                    &out_shape,
                    out,
                    &so[..ndim],
                    &axes,
                    &s,
                    norm,
                );
            }
            (NdMode::Irfft, InputArray::Complex(c), false) => {
                let sa = c.elements();
                let (out, so) = target::<f64>(new);
                irfftn_c2r_raw::<f64>(
                    &in_shape,
                    c.data.cast(),
                    &sa[..ndim],
                    &out_shape,
                    out,
                    &so[..ndim],
                    &axes,
                    &s,
                    norm,
                );
            }
            (NdMode::Irfft, InputArray::Real(op), true) => {
                let sa = op.elements(&in_shape);
                let (out, so) = target::<f32>(new);
                irfftn_r2r_raw::<f32>(
                    &in_shape,
                    op.data().cast(),
                    &sa[..ndim],
                    &out_shape,
                    out,
                    &so[..ndim],
                    &axes,
                    &s,
                    norm,
                );
            }
            (NdMode::Irfft, InputArray::Real(op), false) => {
                let sa = op.elements(&in_shape);
                let (out, so) = target::<f64>(new);
                irfftn_r2r_raw::<f64>(
                    &in_shape,
                    op.data().cast(),
                    &sa[..ndim],
                    &out_shape,
                    out,
                    &so[..ndim],
                    &axes,
                    &s,
                    norm,
                );
            }
        }
        if let Some(thread) = thread {
            ffi::PyEval_RestoreThread(thread);
        }
        Some(new)
    }
}

unsafe fn freq_impl(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
    real_only: bool,
) -> Output {
    unsafe {
        let [n_obj, d_obj, dev_obj] = arguments([c"n", c"d", c"device"], 3, args, named)?;
        if n_obj.is_null() {
            return None;
        }
        let dev = none_is_null(dev_obj);
        if !dev.is_null() && !is_text(dev, &[c"cpu"]) {
            return None;
        }
        let n = usize::try_from(integer(n_obj)?).ok()?;
        if n == 0 {
            return None;
        }
        let d = if d_obj.is_null() {
            1.0
        } else {
            float_arg(d_obj)?
        };
        if d == 0.0 {
            return None;
        }
        if t.native {
            return Some(to_py(
                py,
                fft_dyn::fftfreq(n, d, real_only).ok()?,
                None,
                false,
            ));
        }
        let out_len = if real_only { n / 2 + 1 } else { n };
        let new = new_array(py, t, Kind::F64.type_num(), &[out_len], 0);
        if new.is_null() {
            return Some(new);
        }
        let (out, so) = target::<f64>(new);
        if real_only {
            rfftfreq_raw(n, d, out, so[0]);
        } else {
            fftfreq_raw(n, d, out, so[0]);
        }
        Some(new)
    }
}

unsafe fn shift_impl(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
    inverse: bool,
) -> Output {
    unsafe {
        let [x_obj, axes_obj] = arguments([c"x", c"axes"], 2, args, named)?;
        if t.native {
            let (a, num) = dyn_operand(py, x_obj)?;
            if a.ndim() == 0 {
                return None;
            }
            let axes: Vec<usize> = if none_is_null(axes_obj).is_null() {
                (0..a.ndim()).collect()
            } else {
                let mut out = Vec::new();
                for item in items(axes_obj)? {
                    out.push(position(integer(item)?, a.ndim())?);
                }
                out
            };
            let res = run(py, a.len(), || fft_dyn::fftshift(&a, &axes, inverse)).ok()?;
            return Some(to_py(py, res, Some(num), false));
        }
        let inp = InputArray::from_py(t, x_obj)?;
        let ndim = inp.ndim();
        let axes: Vec<usize> = if none_is_null(axes_obj).is_null() {
            (0..ndim).collect()
        } else {
            let mut out = Vec::new();
            for item in items(axes_obj)? {
                out.push(position(integer(item)?, ndim)?);
            }
            out
        };
        let shape = inp.shape();
        let order = inp.order();
        let new = new_array(py, t, inp.type_num(), shape, order);
        if new.is_null() {
            return Some(new);
        }
        if !shape.contains(&0) {
            let f = crate::array::of(new);
            let mut dst_strides = [0isize; MAX_NDIM];
            for (i, s) in dst_strides[..ndim].iter_mut().enumerate() {
                *s = *f.strides.add(i);
            }
            let large = shape.iter().product::<usize>() >= DETACH_FROM;
            let thread = large.then(|| ffi::PyEval_SaveThread());
            fftshift_raw(
                shape,
                &axes,
                inverse,
                inp.data(),
                inp.strides_bytes(),
                f.data.cast(),
                &dst_strides[..ndim],
                inp.elem_size(),
            );
            if let Some(thread) = thread {
                ffi::PyEval_RestoreThread(thread);
            }
        }
        Some(new)
    }
}

pub unsafe fn fft(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe { fft_1d(py, t, args, named, false) }
}
pub unsafe fn ifft(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe { fft_1d(py, t, args, named, true) }
}
pub unsafe fn fft2(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe { fft_nd(py, t, args, named, true, NdMode::Fft) }
}
pub unsafe fn ifft2(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe { fft_nd(py, t, args, named, true, NdMode::Ifft) }
}
pub unsafe fn fftn(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe { fft_nd(py, t, args, named, false, NdMode::Fft) }
}
pub unsafe fn ifftn(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe { fft_nd(py, t, args, named, false, NdMode::Ifft) }
}
pub unsafe fn rfft(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe { rfft_1d(py, t, args, named, false) }
}
pub unsafe fn irfft(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe { irfft_1d(py, t, args, named, false) }
}
pub unsafe fn rfft2(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe { fft_nd(py, t, args, named, true, NdMode::Rfft) }
}
pub unsafe fn irfft2(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe { fft_nd(py, t, args, named, true, NdMode::Irfft) }
}
pub unsafe fn rfftn(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe { fft_nd(py, t, args, named, false, NdMode::Rfft) }
}
pub unsafe fn irfftn(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe { fft_nd(py, t, args, named, false, NdMode::Irfft) }
}
pub unsafe fn hfft(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe { irfft_1d(py, t, args, named, true) }
}
pub unsafe fn ihfft(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe { rfft_1d(py, t, args, named, true) }
}
pub unsafe fn fftfreq(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe { freq_impl(py, t, args, named, false) }
}
pub unsafe fn rfftfreq(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe { freq_impl(py, t, args, named, true) }
}
pub unsafe fn fftshift(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe { shift_impl(py, t, args, named, false) }
}
pub unsafe fn ifftshift(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe { shift_impl(py, t, args, named, true) }
}
