//! Python bindings for complex number functions and methods (`angle`, `conj`, `conjugate`,
//! `imag`, `real`, `real_if_close`, `iscomplex`, `iscomplexobj`, `isreal`, `isrealobj`,
//! `sort_complex`, `ndarray.conj`, `ndarray.conjugate`).

use std::ffi::c_int;
use std::ptr::null_mut;

use numers::complex_dyn;
use numers::raw::{
    self, RawBool, all_imag_close_raw, angle_complex_raw, angle_real_raw, conj_raw, iscomplex_raw,
    isreal_raw, sort_complex_rows,
};
use numers::{Cast, Complex, DynArray, MAX_NDIM};
use numpy::npyffi::{NPY_ARRAY_ALIGNED, NPY_ARRAY_WRITEABLE, NPY_TYPES, PyArrayObject};
use pyo3::ffi::{self, PyObject};
use pyo3::prelude::*;

use crate::array::{Types, fields};
use crate::bridge::{operand, to_python, type_num};
use crate::function::{Named, arguments};
use crate::operand::{Kind, Operand, with_type};
use crate::reduce::flag;
use crate::shape_fn::view_from;
use crate::sort::{array, none_is_null, target};
use crate::ufunc::{DETACH_FROM, WARN_ON_WRITE, memory_order, new_array};

type Output = Option<*mut PyObject>;

const SWAPPED: u8 = if cfg!(target_endian = "little") {
    b'>'
} else {
    b'<'
};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum ComplexKind {
    C64,
    C128,
}

impl ComplexKind {
    #[inline]
    pub fn type_num(self) -> c_int {
        match self {
            ComplexKind::C64 => NPY_TYPES::NPY_CFLOAT as c_int,
            ComplexKind::C128 => NPY_TYPES::NPY_CDOUBLE as c_int,
        }
    }

    #[inline]
    pub fn real_type_num(self) -> c_int {
        match self {
            ComplexKind::C64 => NPY_TYPES::NPY_FLOAT as c_int,
            ComplexKind::C128 => NPY_TYPES::NPY_DOUBLE as c_int,
        }
    }

    #[inline]
    pub fn elem_size(self) -> usize {
        match self {
            ComplexKind::C64 => size_of::<Complex<f32>>(),
            ComplexKind::C128 => size_of::<Complex<f64>>(),
        }
    }

    #[inline]
    pub fn real_elem_size(self) -> usize {
        match self {
            ComplexKind::C64 => size_of::<f32>(),
            ComplexKind::C128 => size_of::<f64>(),
        }
    }
}

pub(crate) struct ComplexArray {
    pub kind: ComplexKind,
    pub type_num: c_int,
    pub ndim: usize,
    pub shape: [usize; MAX_NDIM],
    pub strides_bytes: [isize; MAX_NDIM],
    pub data: *const u8,
    pub writeable: bool,
}

impl ComplexArray {
    pub unsafe fn from_py(t: &Types, obj: *mut PyObject) -> Option<Self> {
        unsafe {
            let ca = Self::from_py_for_view(t, obj)?;
            let es = ca.kind.elem_size() as isize;
            for i in 0..ca.ndim {
                if ca.shape[i] > 1 && ca.strides_bytes[i] % es != 0 {
                    return None;
                }
            }
            Some(ca)
        }
    }

    pub unsafe fn from_py_for_view(t: &Types, obj: *mut PyObject) -> Option<Self> {
        if obj.is_null() {
            return None;
        }
        unsafe {
            let f = fields(t, obj)?;
            let descr = &(*f.descr).fields;
            let ndim = f.nd as usize;
            if f.flags & NPY_ARRAY_ALIGNED == 0
                || descr.byteorder as u8 == SWAPPED
                || ndim > MAX_NDIM
            {
                return None;
            }
            let kind = match descr.type_num {
                x if x == NPY_TYPES::NPY_CFLOAT as c_int => ComplexKind::C64,
                x if x == NPY_TYPES::NPY_CDOUBLE as c_int => ComplexKind::C128,
                _ => return None,
            };
            let mut shape = [1usize; MAX_NDIM];
            let mut strides_bytes = [0isize; MAX_NDIM];
            for i in 0..ndim {
                shape[i] = *f.dimensions.add(i) as usize;
                strides_bytes[i] = *f.strides.add(i);
            }
            Some(ComplexArray {
                kind,
                type_num: descr.type_num,
                ndim,
                shape,
                strides_bytes,
                data: f.data.cast(),
                writeable: f.flags & NPY_ARRAY_WRITEABLE != 0,
            })
        }
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape[..self.ndim]
    }

    pub fn elements(&self) -> [isize; MAX_NDIM] {
        let es = self.kind.elem_size() as isize;
        self.strides_bytes.map(|s| s / es)
    }

    pub fn order(&self) -> c_int {
        memory_order(self.shape(), &[&self.strides_bytes[..self.ndim]]).unwrap_or(0)
    }

    pub fn extent(&self) -> (usize, usize) {
        let (mut lo, mut hi) = (
            self.data as usize,
            self.data as usize + self.kind.elem_size(),
        );
        for (&n, &s) in self.shape().iter().zip(&self.strides_bytes) {
            let span = s * (n as isize - 1).max(0);
            if span < 0 {
                lo = lo.wrapping_add_signed(span);
            } else {
                hi = hi.wrapping_add_signed(span);
            }
        }
        (lo, hi)
    }
}

/// The array in `obj` for the core, with NumPy's type number of its elements: numers' own arrays
/// and NumPy arrays of the types numers knows. `None` for anything else.
pub(crate) unsafe fn dyn_operand(py: Python<'_>, obj: *mut PyObject) -> Option<(DynArray, c_int)> {
    if obj.is_null() {
        return None;
    }
    let (a, num) = unsafe { operand(Borrowed::from_ptr(py, obj).as_any())? };
    type_num(a.dtype())?;
    Some((a, num))
}

/// A result of the core for Python (see [`to_python`]); null with the error set if that fails.
pub(crate) fn to_py(
    py: Python<'_>,
    a: DynArray,
    num: Option<c_int>,
    scalar: bool,
) -> *mut PyObject {
    to_python(py, a, num, scalar).map_or_else(
        |e| {
            e.restore(py);
            null_mut()
        },
        Bound::into_ptr,
    )
}

/// `f()`, detached from Python when it works on `n` elements or more.
pub(crate) fn run<R: Send>(py: Python<'_>, n: usize, f: impl FnOnce() -> R + Send) -> R {
    if n >= DETACH_FROM { py.detach(f) } else { f() }
}

/// Whether `obj` is a numers array as it is: what `real`/`real_if_close` give back unchanged.
unsafe fn ours(t: &Types, obj: *mut PyObject) -> bool {
    let ty = unsafe { ffi::Py_TYPE(obj) };
    ty == t.array || ty == t.native_type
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

unsafe fn run_conj_complex(_py: Python<'_>, c: &ComplexArray, dst: *mut PyObject) {
    let shape = c.shape();
    let ndim = c.ndim;
    let sa = c.elements();
    let large = shape.iter().product::<usize>() >= DETACH_FROM;
    let thread = large.then(|| unsafe { ffi::PyEval_SaveThread() });
    unsafe {
        match c.kind {
            ComplexKind::C64 => {
                let (out, so) = target::<Complex<f32>>(dst);
                conj_raw::<f32>(shape, (c.data.cast(), &sa[..ndim]), (out, &so[..ndim]));
            }
            ComplexKind::C128 => {
                let (out, so) = target::<Complex<f64>>(dst);
                conj_raw::<f64>(shape, (c.data.cast(), &sa[..ndim]), (out, &so[..ndim]));
            }
        }
    }
    if let Some(thread) = thread {
        unsafe { ffi::PyEval_RestoreThread(thread) };
    }
}

/// Complex path for `numpy.conj` / `numpy.conjugate` ufunc.
pub(crate) unsafe fn conj_ufunc(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    out: Option<*mut PyObject>,
) -> Output {
    if args.len() != 1 {
        return None;
    }
    if t.native {
        let (a, _) = unsafe { dyn_operand(py, args[0])? };
        if a.ndim() == 0 {
            return None; // NumPy gives a scalar
        }
        let given = match out {
            Some(o) => Some(unsafe { dyn_operand(py, o)? }.0),
            None => None,
        };
        let res = run(py, a.len(), || complex_dyn::conj(&a, given.as_ref())).ok()?;
        return Some(match out {
            Some(o) => unsafe { ffi::Py_NewRef(o) },
            None => to_py(py, res, None, false),
        });
    }
    unsafe {
        let c = ComplexArray::from_py(t, args[0])?;
        if c.ndim == 0 {
            return None;
        }
        let shape = c.shape();
        if let Some(out_obj) = out {
            let f = fields(t, out_obj)?;
            let x = ComplexArray::from_py(t, out_obj)?;
            let repeats = |(&n, &s): (&usize, &isize)| n > 1 && s == 0;
            if x.type_num != c.type_num
                || x.shape() != shape
                || f.flags & (NPY_ARRAY_WRITEABLE | WARN_ON_WRITE) != NPY_ARRAY_WRITEABLE
                || shape.iter().zip(&x.strides_bytes).any(repeats)
            {
                return None;
            }
            let (lo, hi) = x.extent();
            let (from, to) = c.extent();
            let same = c.data == x.data
                && c.shape() == x.shape()
                && c.strides_bytes[..c.ndim] == x.strides_bytes[..x.ndim];
            if !same && from < hi && lo < to {
                let new = conj_ufunc(py, t, args, None)?;
                let ok = !new.is_null() && crate::native::copy_into(py, out_obj, new) == 0;
                ffi::Py_XDECREF(new);
                return Some(if ok {
                    ffi::Py_NewRef(out_obj)
                } else {
                    null_mut()
                });
            }
            ffi::Py_INCREF(out_obj);
            run_conj_complex(py, &c, out_obj);
            return Some(out_obj);
        }
        let new = new_array(py, t, c.type_num, shape, c.order());
        if new.is_null() {
            return Some(new);
        }
        run_conj_complex(py, &c, new);
        Some(new)
    }
}

/// `ndarray.conj()` / `ndarray.conjugate()`.
pub unsafe fn ndarray_conj(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    if args.len() != 1 || !named.is_empty() {
        return None;
    }
    if t.native {
        let (a, _) = unsafe { dyn_operand(py, args[0])? };
        if complex_dyn::real_dtype(a.dtype()).is_none() {
            return (a.ndim() > 0).then(|| unsafe { ffi::Py_NewRef(args[0]) });
        }
        if a.ndim() == 0 {
            return None;
        }
        let res = run(py, a.len(), || complex_dyn::conj(&a, None)).ok()?;
        return Some(to_py(py, res, None, false));
    }
    unsafe {
        if let Some(c) = ComplexArray::from_py(t, args[0]) {
            if c.ndim == 0 {
                return None;
            }
            let new = new_array(py, t, c.type_num, c.shape(), c.order());
            if new.is_null() {
                return Some(new);
            }
            run_conj_complex(py, &c, new);
            return Some(new);
        }
        let _real = array(t, args[0])?;
        Some(ffi::Py_NewRef(args[0]))
    }
}

/// `numpy.real(val)` — zero-copy view for complex inputs, identity/view for real inputs.
pub unsafe fn real(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let [val] = arguments([c"val"], 1, args, named)?;
        if val.is_null() {
            return None;
        }
        if t.native {
            let (a, num) = dyn_operand(py, val)?;
            let complex = complex_dyn::real_dtype(a.dtype()).is_some();
            if !complex && (ours(t, val) || a.ndim() == 0) {
                return Some(ffi::Py_NewRef(val));
            }
            let res = complex_dyn::real(&a).ok()?;
            return Some(to_py(py, res, (!complex).then_some(num), false));
        }
        if let Some(c) = ComplexArray::from_py_for_view(t, val) {
            return view_from(
                py,
                t,
                val,
                c.kind.real_type_num(),
                c.shape(),
                &c.strides_bytes[..c.ndim],
                c.data.cast_mut(),
                c.writeable,
            );
        }
        let f = fields(t, val)?;
        let op = Operand::from_array(f)?;
        if ffi::Py_TYPE(val) == t.array || ffi::Py_TYPE(val) == t.native_type || op.ndim == 0 {
            return Some(ffi::Py_NewRef(val));
        }
        view_from(
            py,
            t,
            val,
            op.type_num,
            op.shape(),
            &op.strides[..op.ndim],
            op.data().cast_mut(),
            f.flags & NPY_ARRAY_WRITEABLE != 0,
        )
    }
}

/// `numpy.imag(val)` — zero-copy view for complex inputs, zeros of matching shape/dtype for real.
pub unsafe fn imag(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let [val] = arguments([c"val"], 1, args, named)?;
        if val.is_null() {
            return None;
        }
        if t.native {
            let (a, num) = dyn_operand(py, val)?;
            let complex = complex_dyn::real_dtype(a.dtype()).is_some();
            if !complex && a.ndim() == 0 {
                return None;
            }
            let res = complex_dyn::imag(&a).ok()?;
            return Some(to_py(py, res, (!complex).then_some(num), false));
        }
        if let Some(c) = ComplexArray::from_py_for_view(t, val) {
            return view_from(
                py,
                t,
                val,
                c.kind.real_type_num(),
                c.shape(),
                &c.strides_bytes[..c.ndim],
                c.data.add(c.kind.real_elem_size()).cast_mut(),
                c.writeable,
            );
        }
        let op = array(t, val)?;
        let shape = op.shape();
        let order = memory_order(shape, &[&op.strides[..op.ndim]]).unwrap_or(0);
        let new = new_array(py, t, op.type_num, shape, order);
        if new.is_null() {
            return Some(new);
        }
        let count: usize = shape.iter().product();
        let f = crate::array::of(new);
        if count > 0 {
            std::ptr::write_bytes(f.data, 0, count * op.kind.size());
        }
        if ffi::Py_TYPE(new) == t.native_type {
            if let Err(e) = Borrowed::from_ptr(py, new).setattr("writeable", false) {
                e.restore(py);
                ffi::Py_DECREF(new);
                return Some(null_mut());
            }
        } else {
            (*new.cast::<PyArrayObject>()).fields.flags &= !NPY_ARRAY_WRITEABLE;
        }
        Some(new)
    }
}

/// `numpy.real_if_close(a, tol=100)`.
pub unsafe fn real_if_close(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe {
        let [a, tol] = arguments([c"a", c"tol"], 2, args, named)?;
        if a.is_null() {
            return None;
        }
        let tol = if none_is_null(tol).is_null() {
            100.0
        } else {
            float_arg(tol)?
        };
        if t.native {
            let (x, num) = dyn_operand(py, a)?;
            if x.ndim() == 0 {
                return None;
            }
            return match run(py, x.len(), || complex_dyn::real_if_close(&x, tol)).ok()? {
                Some(re) => Some(to_py(py, re, None, false)),
                None if ours(t, a) => Some(ffi::Py_NewRef(a)),
                None => Some(to_py(py, x, Some(num), false)),
            };
        }
        if let Some(c) = ComplexArray::from_py(t, a) {
            if c.ndim == 0 {
                return None;
            }
            let shape = c.shape();
            let ndim = c.ndim;
            let sa = c.elements();
            let large = shape.iter().product::<usize>() >= DETACH_FROM;
            let thread = large.then(|| ffi::PyEval_SaveThread());
            let close = match c.kind {
                ComplexKind::C64 => {
                    all_imag_close_raw::<f32>(shape, (c.data.cast(), &sa[..ndim]), tol)
                }
                ComplexKind::C128 => {
                    all_imag_close_raw::<f64>(shape, (c.data.cast(), &sa[..ndim]), tol)
                }
            };
            if let Some(thread) = thread {
                ffi::PyEval_RestoreThread(thread);
            }
            if close {
                return view_from(
                    py,
                    t,
                    a,
                    c.kind.real_type_num(),
                    shape,
                    &c.strides_bytes[..ndim],
                    c.data.cast_mut(),
                    c.writeable,
                );
            }
            if ffi::Py_TYPE(a) == t.array || ffi::Py_TYPE(a) == t.native_type {
                return Some(ffi::Py_NewRef(a));
            }
            return view_from(
                py,
                t,
                a,
                c.type_num,
                shape,
                &c.strides_bytes[..ndim],
                c.data.cast_mut(),
                c.writeable,
            );
        }
        let op = array(t, a)?;
        if ffi::Py_TYPE(a) == t.array || ffi::Py_TYPE(a) == t.native_type {
            return Some(ffi::Py_NewRef(a));
        }
        let f = fields(t, a)?;
        view_from(
            py,
            t,
            a,
            op.type_num,
            op.shape(),
            &op.strides[..op.ndim],
            op.data().cast_mut(),
            f.flags & NPY_ARRAY_WRITEABLE != 0,
        )
    }
}

/// `numpy.angle(z, deg=False)`.
pub unsafe fn angle(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let [z, deg] = arguments([c"z", c"deg"], 2, args, named)?;
        if z.is_null() {
            return None;
        }
        let deg = flag(deg)?;
        if t.native {
            let (a, _) = dyn_operand(py, z)?;
            let res = run(py, a.len(), || complex_dyn::angle(&a, deg)).ok()?;
            return Some(to_py(py, res, None, true));
        }
        if let Some(c) = ComplexArray::from_py(t, z) {
            if c.ndim == 0 {
                return None;
            }
            let shape = c.shape();
            let ndim = c.ndim;
            let new = new_array(py, t, c.kind.real_type_num(), shape, c.order());
            if new.is_null() {
                return Some(new);
            }
            let sa = c.elements();
            let large = shape.iter().product::<usize>() >= DETACH_FROM;
            let thread = large.then(|| ffi::PyEval_SaveThread());
            match c.kind {
                ComplexKind::C64 => {
                    let (out, so) = target::<f32>(new);
                    angle_complex_raw::<f32>(
                        shape,
                        (c.data.cast(), &sa[..ndim]),
                        (out, &so[..ndim]),
                        deg,
                    );
                }
                ComplexKind::C128 => {
                    let (out, so) = target::<f64>(new);
                    angle_complex_raw::<f64>(
                        shape,
                        (c.data.cast(), &sa[..ndim]),
                        (out, &so[..ndim]),
                        deg,
                    );
                }
            }
            if let Some(thread) = thread {
                ffi::PyEval_RestoreThread(thread);
            }
            return Some(new);
        }
        let mut op = array(t, z)?;
        let out_kind = match op.kind {
            Kind::Bool => Kind::F64,
            Kind::I8 | Kind::U8 => return None, // NumPy promotes int8/uint8 to float16
            Kind::I16 | Kind::U16 | Kind::F32 => Kind::F32,
            _ => Kind::F64,
        };
        let shape = op.shape().to_vec();
        let ndim = shape.len();
        let order = memory_order(&shape, &[&op.strides[..ndim]]).unwrap_or(0);
        op.convert(out_kind);
        let new = new_array(py, t, out_kind.type_num(), &shape, order);
        if new.is_null() {
            return Some(new);
        }
        let sa = op.elements(&shape);
        let large = shape.iter().product::<usize>() >= DETACH_FROM;
        let thread = large.then(|| ffi::PyEval_SaveThread());
        match out_kind {
            Kind::F32 => {
                let (out, so) = target::<f32>(new);
                angle_real_raw::<f32>(
                    &shape,
                    (op.data().cast(), &sa[..ndim]),
                    (out, &so[..ndim]),
                    deg,
                );
            }
            Kind::F64 => {
                let (out, so) = target::<f64>(new);
                angle_real_raw::<f64>(
                    &shape,
                    (op.data().cast(), &sa[..ndim]),
                    (out, &so[..ndim]),
                    deg,
                );
            }
            _ => unreachable!(),
        }
        if let Some(thread) = thread {
            ffi::PyEval_RestoreThread(thread);
        }
        Some(new)
    }
}

unsafe fn is_complex_or_real(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
    check_real: bool,
) -> Output {
    unsafe {
        let [x] = arguments([c"x"], 1, args, named)?;
        if x.is_null() {
            return None;
        }
        if t.native {
            let (a, _) = dyn_operand(py, x)?;
            let res = run(py, a.len(), || {
                complex_dyn::is_complex_or_real(&a, check_real)
            })
            .ok()?;
            return Some(to_py(py, res, None, true));
        }
        if let Some(c) = ComplexArray::from_py(t, x) {
            if c.ndim == 0 {
                return None;
            }
            let shape = c.shape();
            let ndim = c.ndim;
            let new = new_array(py, t, Kind::Bool.type_num(), shape, c.order());
            if new.is_null() {
                return Some(new);
            }
            let sa = c.elements();
            let (out, so) = target::<RawBool>(new);
            let large = shape.iter().product::<usize>() >= DETACH_FROM;
            let thread = large.then(|| ffi::PyEval_SaveThread());
            match (c.kind, check_real) {
                (ComplexKind::C64, false) => {
                    iscomplex_raw::<f32>(shape, (c.data.cast(), &sa[..ndim]), (out, &so[..ndim]));
                }
                (ComplexKind::C128, false) => {
                    iscomplex_raw::<f64>(shape, (c.data.cast(), &sa[..ndim]), (out, &so[..ndim]));
                }
                (ComplexKind::C64, true) => {
                    isreal_raw::<f32>(shape, (c.data.cast(), &sa[..ndim]), (out, &so[..ndim]));
                }
                (ComplexKind::C128, true) => {
                    isreal_raw::<f64>(shape, (c.data.cast(), &sa[..ndim]), (out, &so[..ndim]));
                }
            }
            if let Some(thread) = thread {
                ffi::PyEval_RestoreThread(thread);
            }
            return Some(new);
        }
        let op = array(t, x)?;
        let shape = op.shape();
        let order = memory_order(shape, &[&op.strides[..op.ndim]]).unwrap_or(0);
        let new = new_array(py, t, Kind::Bool.type_num(), shape, order);
        if new.is_null() {
            return Some(new);
        }
        let count: usize = shape.iter().product();
        if count > 0 {
            let f = crate::array::of(new);
            std::ptr::write_bytes(f.data, u8::from(check_real), count);
        }
        Some(new)
    }
}

/// `numpy.iscomplex(x)`.
pub unsafe fn iscomplex(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe { is_complex_or_real(py, t, args, named, false) }
}

/// `numpy.isreal(x)`.
pub unsafe fn isreal(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe { is_complex_or_real(py, t, args, named, true) }
}

unsafe fn is_complex_or_real_obj(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
    check_real: bool,
) -> Output {
    unsafe {
        let [x] = arguments([c"x"], 1, args, named)?;
        if x.is_null() {
            return None;
        }
        let native = if t.native {
            crate::bridge::dyn_array(Borrowed::from_ptr(py, x).as_any())
        } else {
            None
        };
        let is_complex = if let Some(a) = native {
            type_num(a.dtype())?; // other byte orders and the like: NumPy knows
            complex_dyn::real_dtype(a.dtype()).is_some()
        } else if let Some(f) = fields(t, x) {
            (*f.descr).fields.kind as u8 == b'c'
        } else if ffi::PyComplex_CheckExact(x) != 0 {
            true
        } else if ffi::PyFloat_CheckExact(x) != 0
            || ffi::PyLong_CheckExact(x) != 0
            || ffi::PyBool_Check(x) != 0
        {
            false
        } else {
            let ty = ffi::Py_TYPE(x);
            if t.complex_scalars.contains(&ty) {
                true
            } else if t.scalars.contains(&ty) {
                false
            } else {
                return None;
            }
        };
        let res = if check_real { !is_complex } else { is_complex };
        Some(ffi::Py_NewRef(if res {
            ffi::Py_True()
        } else {
            ffi::Py_False()
        }))
    }
}

/// `numpy.iscomplexobj(x)`.
pub unsafe fn iscomplexobj(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe { is_complex_or_real_obj(py, t, args, named, false) }
}

/// `numpy.isrealobj(x)`.
pub unsafe fn isrealobj(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe { is_complex_or_real_obj(py, t, args, named, true) }
}

/// `numpy.sort_complex(a)`.
pub unsafe fn sort_complex(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe {
        let [a] = arguments([c"a"], 1, args, named)?;
        if a.is_null() {
            return None;
        }
        if t.native {
            let (x, _) = dyn_operand(py, a)?;
            let res = run(py, x.len(), || complex_dyn::sort_complex(&x)).ok()?;
            return Some(to_py(py, res, None, false));
        }
        if let Some(c) = ComplexArray::from_py(t, a) {
            if c.ndim == 0 {
                return None;
            }
            let shape = c.shape();
            let ndim = c.ndim;
            let new = new_array(py, t, c.type_num, shape, c.order());
            if new.is_null() {
                return Some(new);
            }
            let sa = c.elements();
            let large = shape.iter().product::<usize>() >= DETACH_FROM;
            let thread = large.then(|| ffi::PyEval_SaveThread());
            match c.kind {
                ComplexKind::C64 => {
                    let (out, so) = target::<Complex<f32>>(new);
                    sort_complex_rows::<f32>(
                        shape,
                        ndim - 1,
                        (c.data.cast(), &sa[..ndim]),
                        (out, &so[..ndim]),
                    );
                }
                ComplexKind::C128 => {
                    let (out, so) = target::<Complex<f64>>(new);
                    sort_complex_rows::<f64>(
                        shape,
                        ndim - 1,
                        (c.data.cast(), &sa[..ndim]),
                        (out, &so[..ndim]),
                    );
                }
            }
            if let Some(thread) = thread {
                ffi::PyEval_RestoreThread(thread);
            }
            return Some(new);
        }
        let op = array(t, a)?;
        let shape = op.shape();
        let ndim = op.ndim;
        let order = memory_order(shape, &[&op.strides[..ndim]]).unwrap_or(0);
        // NumPy `sort_complex` promotes `bhBH` (int8/uint8/int16/uint16) to `complex64`,
        // and all other non-complex real/bool/float dtypes to `complex128`.
        let out_kind = match op.kind {
            Kind::I8 | Kind::U8 | Kind::I16 | Kind::U16 => ComplexKind::C64,
            _ => ComplexKind::C128,
        };
        let new = new_array(py, t, out_kind.type_num(), shape, order);
        if new.is_null() {
            return Some(new);
        }
        let sa = op.elements(shape);
        let large = shape.iter().product::<usize>() >= DETACH_FROM;
        let thread = large.then(|| ffi::PyEval_SaveThread());
        match out_kind {
            ComplexKind::C64 => {
                let (out, so) = target::<Complex<f32>>(new);
                with_type!(op.kind, A => {
                    raw::unary::<A, Complex<f32>>(
                        shape,
                        (op.data().cast(), &sa[..ndim]),
                        (out, &so[..ndim]),
                        |v| Complex::new(<A as Cast<f32>>::cast(v), 0.0),
                    );
                });
                sort_complex_rows::<f32>(
                    shape,
                    ndim - 1,
                    (out.cast_const(), &so[..ndim]),
                    (out, &so[..ndim]),
                );
            }
            ComplexKind::C128 => {
                let (out, so) = target::<Complex<f64>>(new);
                with_type!(op.kind, A => {
                    raw::unary::<A, Complex<f64>>(
                        shape,
                        (op.data().cast(), &sa[..ndim]),
                        (out, &so[..ndim]),
                        |v| Complex::new(<A as Cast<f64>>::cast(v), 0.0),
                    );
                });
                sort_complex_rows::<f64>(
                    shape,
                    ndim - 1,
                    (out.cast_const(), &so[..ndim]),
                    (out, &so[..ndim]),
                );
            }
        }
        if let Some(thread) = thread {
            ffi::PyEval_RestoreThread(thread);
        }
        Some(new)
    }
}
