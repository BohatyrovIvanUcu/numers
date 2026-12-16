//! Python bindings for Wave 1e functions: `diff`, `ediff1d`, `gradient`, `trapezoid`,
//! `convolve`, `correlate`, `interp`, `cov`, `corrcoef`, `digitize`, `histogram_bin_edges`,
//! `histogram2d`, `histogramdd`, `lexsort`, `isin`, `intersect1d`, `union1d`, `setdiff1d`,
//! `setxor1d`, `unique_all`, `unique_counts`, `unique_inverse`, `unique_values`.

use std::ffi::{CStr, c_int};
use std::ptr::null_mut;

use numers::extra_dyn::{self, Bins, Spacing};
use numers::raw::{self, RawBool, broadcast_shape, broadcast_strides};
use numers::shape_dyn::unstack;
use numers::{
    Array, Cast, ConvolveMode, DType, DynArray, Float, GradientSpacing, HistBins, MAX_NDIM, Number,
    Reduce, View,
};
use numpy::npyffi::{PY_ARRAY_API, npy_intp};
use pyo3::ffi::{self, PyObject};
use pyo3::prelude::*;
use pyo3::types::{PyList, PyTuple};

use crate::array::Types;
use crate::bridge::{operand, to_python, type_num};
use crate::create_fn::{CoreValue, core_result, core_run, core_tuple, core_value};
use crate::function::{Named, arguments};
use crate::linalg::{dyn_to_py, watched, watched_core};
use crate::operand::{Kind, Operand, Weight, common_number, with_type};
use crate::reduce::{flag, integer, is_dtype};
use crate::sort::{array, is_text, items, none_is_null, position, row, target, tuple};
use crate::ufunc::{Op, common, memory_order, new_array, new_scalar};

type Output = Option<*mut PyObject>;

/// Evaluates `$body` with `$t` as the Rust numeric type (`Number`) of `$kind`.
macro_rules! with_number {
    ($kind:expr, $t:ident => $body:expr) => {
        match $kind {
            Kind::Bool => {}
            Kind::U8 => {
                type $t = u8;
                $body
            }
            Kind::I8 => {
                type $t = i8;
                $body
            }
            Kind::U16 => {
                type $t = u16;
                $body
            }
            Kind::I16 => {
                type $t = i16;
                $body
            }
            Kind::U32 => {
                type $t = u32;
                $body
            }
            Kind::I32 => {
                type $t = i32;
                $body
            }
            Kind::U64 => {
                type $t = u64;
                $body
            }
            Kind::I64 => {
                type $t = i64;
                $body
            }
            Kind::F32 => {
                type $t = f32;
                $body
            }
            Kind::F64 => {
                type $t = f64;
                $body
            }
        }
    };
}

/// Allocates a new array, using plain `numpy.ndarray` for 0-D so it matches NumPy.
unsafe fn new_out_array(
    py: Python<'_>,
    t: &Types,
    type_num: c_int,
    shape: &[usize],
    order: c_int,
) -> *mut PyObject {
    if shape.is_empty() {
        return unsafe {
            PY_ARRAY_API.PyArray_NewFromDescr(
                py,
                t.ndarray,
                PY_ARRAY_API.PyArray_DescrFromType(py, type_num),
                0,
                shape.as_ptr() as *mut npy_intp,
                null_mut(),
                null_mut(),
                order,
                null_mut(),
            )
        };
    }
    unsafe { new_array(py, t, type_num, shape, order) }
}

unsafe fn scalar_f64(py: Python<'_>, t: &Types, obj: *mut PyObject) -> Option<f64> {
    let mut op = unsafe { Operand::new(py, t, obj)? };
    if op.ndim != 0 {
        return None;
    }
    op.settle(Kind::F64)?;
    unsafe {
        op.convert(Kind::F64);
        Some(*op.data().cast::<f64>())
    }
}

unsafe fn opt_scalar_f64(py: Python<'_>, t: &Types, obj: *mut PyObject) -> Option<Option<f64>> {
    let obj = none_is_null(obj);
    if obj.is_null() {
        Some(None)
    } else {
        unsafe { scalar_f64(py, t, obj).map(Some) }
    }
}

/// Parses either an array (`Array`/`ndarray`) or a flat 1-D Python list/tuple of numbers into a
/// contiguous `Vec<f64>`.
unsafe fn vec_f64(py: Python<'_>, t: &Types, obj: *mut PyObject) -> Option<Vec<f64>> {
    unsafe {
        if let Some(mut op) = array(t, obj) {
            if op.ndim != 1 {
                return None;
            }
            op.convert(Kind::F64);
            op.flatten();
            let n = op.shape[0];
            return Some(if n == 0 {
                Vec::new()
            } else {
                std::slice::from_raw_parts(op.data().cast::<f64>(), n).to_vec()
            });
        }
        if ffi::PyList_CheckExact(obj) != 0 || ffi::PyTuple_CheckExact(obj) != 0 {
            let elems = items(obj)?;
            let mut out = Vec::with_capacity(elems.len());
            for el in elems {
                out.push(scalar_f64(py, t, el)?);
            }
            return Some(out);
        }
        None
    }
}

/// Converts a sequence (array or 1-D Python list/tuple) into an owned contiguous 1-D `Operand` of
/// `f64`, or uses `array(t, obj)` directly if already an array.
unsafe fn operand_1d_or_list(py: Python<'_>, t: &Types, obj: *mut PyObject) -> Option<Vec<f64>> {
    unsafe { vec_f64(py, t, obj) }
}

unsafe fn array_to_f64_vec(op: &Operand) -> Vec<f64> {
    let shape = op.shape();
    let n: usize = shape.iter().product();
    if n == 0 {
        return Vec::new();
    }
    let mut buf = vec![0.0f64; n];
    let from = op.elements(shape);
    let out_strides = c_strides(shape);
    with_type!(op.kind, T => unsafe {
        raw::unary::<T, f64>(
            shape,
            (op.data().cast(), &from[..shape.len()]),
            (buf.as_mut_ptr(), &out_strides[..shape.len()]),
            <T as Cast<f64>>::cast,
        );
    });
    buf
}

fn c_strides(shape: &[usize]) -> [isize; MAX_NDIM] {
    let mut strides = [0isize; MAX_NDIM];
    let mut step = 1isize;
    for i in (0..shape.len()).rev() {
        strides[i] = step;
        step *= shape[i] as isize;
    }
    strides
}

unsafe fn any_nan(op: &Operand) -> bool {
    if !op.kind.is_float() {
        return false;
    }
    let shape = op.shape();
    let strides = op.elements(shape);
    unsafe {
        match op.kind {
            Kind::F32 => raw::any(
                shape,
                (op.data().cast::<f32>(), &strides[..shape.len()]),
                |x| x.is_nan(),
            ),
            Kind::F64 => raw::any(
                shape,
                (op.data().cast::<f64>(), &strides[..shape.len()]),
                |x| x.is_nan(),
            ),
            _ => false,
        }
    }
}

fn can_cast_same_kind(from: Kind, to: Kind) -> bool {
    if from == to {
        return true;
    }
    match to {
        Kind::Bool => false,
        Kind::I8 | Kind::I16 | Kind::I32 | Kind::I64 => {
            matches!(from, Kind::I8 | Kind::I16 | Kind::I32 | Kind::I64)
        }
        Kind::U8 | Kind::U16 | Kind::U32 | Kind::U64 => {
            matches!(from, Kind::U8 | Kind::U16 | Kind::U32 | Kind::U64)
        }
        Kind::F32 | Kind::F64 => from != Kind::Bool,
    }
}

unsafe fn report_if_err(
    _py: Python<'_>,
    t: &Types,
    name: &CStr,
    errors: c_int,
    obj: *mut PyObject,
) -> Output {
    if errors != 0 && unsafe { (t.report)(name.as_ptr(), errors) } < 0 {
        unsafe { ffi::Py_DECREF(obj) };
        Some(null_mut())
    } else {
        Some(obj)
    }
}

unsafe fn named_tuple(
    py: Python<'_>,
    module: &str,
    class: &str,
    items: &[*mut PyObject],
) -> *mut PyObject {
    unsafe {
        let vals: Vec<_> = items
            .iter()
            .map(|&x| Bound::from_owned_ptr_or_err(py, x))
            .collect();
        let made = (|| {
            let tup = PyTuple::new(py, vals.into_iter().collect::<PyResult<Vec<_>>>()?)?;
            py.import(module)?.getattr(class)?.call1(tup)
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

/// An array for the core with NumPy's type number for it, which may be an unusual one (`long long`
/// next to `long`). `None` for objects numers leaves to NumPy.
unsafe fn core_any(py: Python<'_>, obj: *mut PyObject) -> Option<(DynArray, c_int)> {
    if obj.is_null() {
        return None;
    }
    let (a, num) = operand(unsafe { Borrowed::from_ptr(py, obj) }.as_any())?;
    type_num(a.dtype())?;
    Some((a, num))
}

/// [`core_any`] without the type number.
unsafe fn core_arr(py: Python<'_>, obj: *mut PyObject) -> Option<DynArray> {
    unsafe { core_any(py, obj) }.map(|(a, _)| a)
}

/// A 1-D or wider array for the core, as `array` takes them.
unsafe fn core_nd(py: Python<'_>, obj: *mut PyObject) -> Option<DynArray> {
    let a = unsafe { core_arr(py, obj)? };
    (a.ndim() > 0).then_some(a)
}

/// The inputs of one call to the core with NumPy's type numbers, to give a result the unusual
/// number its inputs share.
#[derive(Default)]
struct Nums {
    seen: Vec<(DType, c_int)>,
    weak: bool,
}

impl Nums {
    unsafe fn array(&mut self, py: Python<'_>, obj: *mut PyObject) -> Option<DynArray> {
        let (a, num) = unsafe { core_any(py, obj)? };
        self.seen.push((a.dtype(), num));
        Some(a)
    }

    /// A 1-D or wider array, as `array` takes them.
    unsafe fn nd(&mut self, py: Python<'_>, obj: *mut PyObject) -> Option<DynArray> {
        let a = unsafe { self.array(py, obj)? };
        (a.ndim() > 0).then_some(a)
    }

    /// A Python number (which takes the type of what it meets) or an array.
    unsafe fn value(&mut self, py: Python<'_>, obj: *mut PyObject) -> Option<CoreValue> {
        unsafe {
            if ffi::PyFloat_CheckExact(obj) != 0
                || ffi::PyLong_CheckExact(obj) != 0
                || ffi::PyBool_Check(obj) != 0
            {
                let v = core_value(py, obj)?;
                match &v {
                    CoreValue::Array(a) => self.seen.push((a.dtype(), type_num(a.dtype())?)),
                    _ => self.weak = true,
                }
                return Some(v);
            }
            self.array(py, obj).map(CoreValue::Array)
        }
    }

    /// An array, a Python number as the 0-d int64 or float64 array `numpy.asanyarray` makes of it,
    /// and `None` inside for Python's `None` or a missing argument.
    unsafe fn part(&mut self, py: Python<'_>, obj: *mut PyObject) -> Option<Option<DynArray>> {
        let obj = none_is_null(obj);
        if obj.is_null() {
            return Some(None);
        }
        Some(Some(match unsafe { self.value(py, obj)? } {
            CoreValue::Int(v) => DynArray::from_vec(vec![v], &[]).ok()?,
            CoreValue::Float(v) => DynArray::from_vec(vec![v], &[]).ok()?,
            CoreValue::Array(a) => a,
        }))
    }

    /// NumPy's type number for a result of type `d` of these inputs, `None` inside for the usual
    /// one. `None` where an unusual number meets other types or Python numbers: NumPy has rules of
    /// its own there.
    fn num(&self, d: DType) -> Option<Option<c_int>> {
        let Some(&odd) = self.seen.iter().find(|&&(t, n)| type_num(t) != Some(n)) else {
            return Some(None);
        };
        if self.weak || self.seen.iter().any(|&x| x != odd) {
            return None;
        }
        Some((odd.0 == d).then_some(odd.1))
    }

    /// [`core_result`] with the type number of [`Nums::num`].
    unsafe fn result(
        &self,
        py: Python<'_>,
        result: numers::Result<DynArray>,
        scalar: bool,
    ) -> Output {
        let a = result.ok()?;
        let num = self.num(a.dtype())?;
        dyn_to_py(py, a, num, scalar)
    }
}

/// A Python number or a 0-d array as `f64`, for the core.
unsafe fn core_f64(py: Python<'_>, obj: *mut PyObject) -> Option<f64> {
    match unsafe { Nums::default().value(py, obj)? } {
        CoreValue::Int(v) => Some(v as f64),
        CoreValue::Float(v) => Some(v),
        CoreValue::Array(a) if a.ndim() == 0 => extra_dyn::f64s(&a).ok()?.first().copied(),
        CoreValue::Array(_) => None,
    }
}

/// `core_f64` of `obj`, `None` inside for Python's `None` or a missing argument.
unsafe fn core_opt_f64(py: Python<'_>, obj: *mut PyObject) -> Option<Option<f64>> {
    let obj = none_is_null(obj);
    if obj.is_null() {
        return Some(None);
    }
    unsafe { core_f64(py, obj) }.map(Some)
}

/// A 1-D array, or an exact list or tuple of numbers, as `f64`s for the core.
unsafe fn core_f64s(py: Python<'_>, obj: *mut PyObject) -> Option<Vec<f64>> {
    unsafe {
        if ffi::PyList_CheckExact(obj) != 0 || ffi::PyTuple_CheckExact(obj) != 0 {
            return items(obj)?.into_iter().map(|x| core_f64(py, x)).collect();
        }
        let a = core_arr(py, obj)?;
        if a.ndim() != 1 {
            return None;
        }
        extra_dyn::f64s(&a).ok()
    }
}

/// `core_f64s` of `obj`, `None` inside for Python's `None` or a missing argument.
unsafe fn core_opt_f64s(py: Python<'_>, obj: *mut PyObject) -> Option<Option<Vec<f64>>> {
    let obj = none_is_null(obj);
    if obj.is_null() {
        return Some(None);
    }
    unsafe { core_f64s(py, obj) }.map(Some)
}

/// The axis `obj` (-1 if missing) of an array with `ndim` axes.
unsafe fn core_axis(obj: *mut PyObject, ndim: usize) -> Option<usize> {
    let i = if obj.is_null() {
        -1
    } else {
        unsafe { integer(obj)? }
    };
    position(i, ndim)
}

/// A result of the core with the floating-point errors met making it, reported as NumPy's `name`
/// does.
unsafe fn core_reported(
    py: Python<'_>,
    t: &Types,
    name: &CStr,
    (result, errors): (numers::Result<DynArray>, c_int),
    nums: &Nums,
    scalar: bool,
) -> Output {
    let a = result.ok()?;
    let num = nums.num(a.dtype())?;
    if errors != 0 && unsafe { (t.report)(name.as_ptr(), errors) } < 0 {
        return Some(null_mut());
    }
    dyn_to_py(py, a, num, scalar)
}

// ---------------------------------------------------------------------------
// 1. diff
// ---------------------------------------------------------------------------

unsafe fn as_diff_part(py: Python<'_>, t: &Types, obj: *mut PyObject) -> Option<Operand> {
    if obj.is_null() {
        return None;
    }
    let mut op = unsafe { Operand::new(py, t, obj)? };
    match op.weight {
        Weight::Int(_) => {
            op.settle(Kind::I64)?;
        }
        Weight::Float(_) => {
            op.settle(Kind::F64)?;
        }
        Weight::Typed => {}
    }
    Some(op)
}

/// `numpy.diff(a, n=1, axis=-1, prepend=np._NoValue, append=np._NoValue)`
pub unsafe fn diff(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let names = [c"a", c"n", c"axis", c"prepend", c"append"];
        let [a_obj, n_obj, axis_obj, pre_obj, app_obj] = arguments(names, 5, args, named)?;
        if a_obj.is_null() {
            return None;
        }
        let n = if n_obj.is_null() {
            1usize
        } else {
            usize::try_from(integer(n_obj)?).ok()?
        };
        if t.native {
            let mut nums = Nums::default();
            let a = nums.array(py, a_obj)?;
            if n == 0 {
                return Some(ffi::Py_NewRef(a_obj));
            }
            if a.ndim() == 0 {
                return None;
            }
            let axis = core_axis(axis_obj, a.ndim())?;
            let (pre, app) = (nums.part(py, pre_obj)?, nums.part(py, app_obj)?);
            let done = watched_core(py, true, a.len(), || {
                extra_dyn::diff(&a, n, axis, pre.as_ref(), app.as_ref())
            });
            return core_reported(py, t, c"diff", done, &nums, false);
        }
        if n == 0 {
            return Some(ffi::Py_NewRef(a_obj));
        }
        let mut a = array(t, a_obj)?;
        let axis = if axis_obj.is_null() {
            position(-1, a.ndim)?
        } else {
            position(integer(axis_obj)?, a.ndim)?
        };

        if pre_obj.is_null() && app_obj.is_null() {
            let shape = a.shape();
            let mut out_shape = shape.to_vec();
            out_shape[axis] = out_shape[axis].saturating_sub(n);
            let strides = a.elements(shape);
            let order = memory_order(&out_shape, &[&strides[..a.ndim]])?;
            let new = new_array(py, t, a.type_num, &out_shape, order);
            if new.is_null() {
                return Some(new);
            }
            let errors = watched(py, a.kind, shape.iter().product(), || {
                if a.kind == Kind::Bool {
                    let (out, so) = target::<RawBool>(new);
                    raw::diff_rows::<RawBool>(
                        shape,
                        axis,
                        n,
                        (a.data().cast(), &strides[..shape.len()]),
                        (out, &so[..shape.len()]),
                        |next, prev| RawBool::from(bool::from(next) ^ bool::from(prev)),
                    );
                } else {
                    with_number!(a.kind, T => {
                        let (out, so) = target::<T>(new);
                        raw::diff_rows::<T>(
                            shape,
                            axis,
                            n,
                            (a.data().cast(), &strides[..shape.len()]),
                            (out, &so[..shape.len()]),
                            T::subtract,
                        );
                    });
                }
            });
            return report_if_err(py, t, c"diff", errors, new);
        }

        // Prepend / append path: build combined contiguous array along `axis`.
        let pre = if !pre_obj.is_null() {
            Some(as_diff_part(py, t, pre_obj)?)
        } else {
            None
        };
        let app = if !app_obj.is_null() {
            Some(as_diff_part(py, t, app_obj)?)
        } else {
            None
        };

        let mut kind = a.kind;
        let mut type_num = a.type_num;
        for part in pre.iter().chain(app.iter()) {
            let both = kind.promote(part.kind);
            type_num = common_number((kind, type_num), (part.kind, part.type_num), both)?;
            kind = both;
        }

        let a_shape = a.shape().to_vec();
        let part_len = |p: &Operand| -> Option<usize> {
            if p.ndim == 0 {
                Some(1)
            } else if p.ndim == a_shape.len()
                && (0..a_shape.len()).all(|i| i == axis || p.shape[i] == a_shape[i])
            {
                Some(p.shape[axis])
            } else {
                None
            }
        };
        let pre_len = match &pre {
            Some(p) => part_len(p)?,
            None => 0,
        };
        let app_len = match &app {
            Some(p) => part_len(p)?,
            None => 0,
        };
        let mut comb_shape = a_shape.clone();
        comb_shape[axis] = pre_len + a_shape[axis] + app_len;
        let comb_total: usize = comb_shape.iter().product();
        let comb_strides = c_strides(&comb_shape);

        let mut out_shape = comb_shape.clone();
        out_shape[axis] = out_shape[axis].saturating_sub(n);
        let new = new_array(py, t, type_num, &out_shape, 0);
        if new.is_null() {
            return Some(new);
        }

        a.convert(kind);
        let mut pre_c = pre;
        if let Some(p) = &mut pre_c {
            p.convert(kind);
        }
        let mut app_c = app;
        if let Some(p) = &mut app_c {
            p.convert(kind);
        }

        let elem_size = kind.size();
        let mut buf = vec![0u8; comb_total * elem_size];
        let copy_slice = |src: &Operand, offset_axis: usize, len_axis: usize, dst: &mut [u8]| {
            if len_axis == 0 || dst.is_empty() {
                return;
            }
            let mut sub_shape = comb_shape.clone();
            sub_shape[axis] = len_axis;
            let src_strides = if src.ndim == 0 {
                [0isize; MAX_NDIM]
            } else {
                src.elements(&sub_shape)
            };
            let dst_base = (offset_axis as isize) * comb_strides[axis];
            with_type!(kind, T => {
                let dp = dst.as_mut_ptr().cast::<T>().offset(dst_base);
                raw::unary::<T, T>(
                    &sub_shape,
                    (src.data().cast(), &src_strides[..sub_shape.len()]),
                    (dp, &comb_strides[..sub_shape.len()]),
                    |x| x,
                );
            });
        };

        if let Some(p) = &pre_c {
            copy_slice(p, 0, pre_len, &mut buf);
        }
        copy_slice(&a, pre_len, a_shape[axis], &mut buf);
        if let Some(p) = &app_c {
            copy_slice(p, pre_len + a_shape[axis], app_len, &mut buf);
        }

        let errors = watched(py, kind, comb_total, || {
            if kind == Kind::Bool {
                let (out, so) = target::<RawBool>(new);
                raw::diff_rows::<RawBool>(
                    &comb_shape,
                    axis,
                    n,
                    (buf.as_ptr().cast(), &comb_strides[..comb_shape.len()]),
                    (out, &so[..out_shape.len()]),
                    |next, prev| RawBool::from(bool::from(next) ^ bool::from(prev)),
                );
            } else {
                with_number!(kind, T => {
                    let (out, so) = target::<T>(new);
                    raw::diff_rows::<T>(
                        &comb_shape,
                        axis,
                        n,
                        (buf.as_ptr().cast(), &comb_strides[..comb_shape.len()]),
                        (out, &so[..out_shape.len()]),
                        T::subtract,
                    );
                });
            }
        });
        report_if_err(py, t, c"diff", errors, new)
    }
}

// ---------------------------------------------------------------------------
// 2. ediff1d
// ---------------------------------------------------------------------------

unsafe fn ediff_extra(
    py: Python<'_>,
    t: &Types,
    obj: *mut PyObject,
    dst_kind: Kind,
) -> Option<Operand> {
    let obj = none_is_null(obj);
    if obj.is_null() {
        return None;
    }
    let mut op = unsafe { Operand::new(py, t, obj)? };
    let src_kind = match op.weight {
        Weight::Int(_) => Kind::I64,
        Weight::Float(_) => Kind::F64,
        Weight::Typed => op.kind,
    };
    if !can_cast_same_kind(src_kind, dst_kind) {
        return None;
    }
    unsafe {
        op.settle(src_kind)?;
        op.convert(dst_kind);
        op.flatten();
    }
    Some(op)
}

/// `numpy.ediff1d(ary, to_end=None, to_begin=None)`
pub unsafe fn ediff1d(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let [ary_obj, end_obj, begin_obj] =
            arguments([c"ary", c"to_end", c"to_begin"], 3, args, named)?;
        if t.native {
            let mut nums = Nums::default();
            let a = nums.array(py, ary_obj)?;
            let (end, begin) = (nums.part(py, end_obj)?, nums.part(py, begin_obj)?);
            let done = watched_core(py, true, a.len(), || {
                extra_dyn::ediff1d(&a, end.as_ref(), begin.as_ref())
            });
            return core_reported(py, t, c"ediff1d", done, &nums, false);
        }
        fields(t, ary_obj)?;
        let mut a = Operand::new(py, t, ary_obj)?;
        if a.kind == Kind::Bool {
            return None;
        }
        a.flatten();
        let n = a.shape[0];

        let begin = if !none_is_null(begin_obj).is_null() {
            Some(ediff_extra(py, t, begin_obj, a.kind)?)
        } else {
            None
        };
        let end = if !none_is_null(end_obj).is_null() {
            Some(ediff_extra(py, t, end_obj, a.kind)?)
        } else {
            None
        };

        let b_len = begin.as_ref().map_or(0, |o| o.shape[0]);
        let e_len = end.as_ref().map_or(0, |o| o.shape[0]);
        let total = b_len + n.saturating_sub(1) + e_len;
        let new = new_array(py, t, a.type_num, &[total], 0);
        if new.is_null() {
            return Some(new);
        }
        let sa = a.strides[0] / a.kind.size() as isize;
        let errors = watched(py, a.kind, total, || {
            with_number!(a.kind, T => {
                let out = target::<T>(new).0;
                let tb = begin
                    .as_ref()
                    .map_or(&[][..], |o| std::slice::from_raw_parts(o.data().cast(), b_len));
                let te = end
                    .as_ref()
                    .map_or(&[][..], |o| std::slice::from_raw_parts(o.data().cast(), e_len));
                raw::ediff1d_raw::<T>(n, (a.data().cast(), sa), tb, te, out);
            });
        });
        report_if_err(py, t, c"ediff1d", errors, new)
    }
}

use crate::array::fields;

// ---------------------------------------------------------------------------
// 3. gradient
// ---------------------------------------------------------------------------

enum ParsedSpacing {
    Uniform(f64),
    Coords(Vec<f64>),
}

/// The axes `axis=` of `numpy.gradient` names, each once: all of them for `None`.
unsafe fn gradient_axes(axis_obj: *mut PyObject, ndim: usize) -> Option<Vec<usize>> {
    unsafe {
        if none_is_null(axis_obj).is_null() {
            return Some((0..ndim).collect());
        }
        if ffi::PyTuple_CheckExact(axis_obj) == 0 {
            return Some(vec![position(integer(axis_obj)?, ndim)?]);
        }
        let m = ffi::PyTuple_Size(axis_obj);
        let mut v = Vec::with_capacity(m as usize);
        for i in 0..m {
            let ax = position(integer(ffi::PyTuple_GetItem(axis_obj, i))?, ndim)?;
            if v.contains(&ax) {
                return None;
            }
            v.push(ax);
        }
        Some(v)
    }
}

/// `numpy.gradient(f, *varargs, axis=None, edge_order=1)`
pub unsafe fn gradient(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        if args.is_empty() {
            return None;
        }
        let mut axis_obj: *mut PyObject = null_mut();
        let mut eo_obj: *mut PyObject = null_mut();
        for &(name, val) in named {
            if ffi::PyUnicode_CompareWithASCIIString(name, c"axis".as_ptr()) == 0 {
                if !axis_obj.is_null() {
                    return None;
                }
                axis_obj = val;
            } else if ffi::PyUnicode_CompareWithASCIIString(name, c"edge_order".as_ptr()) == 0 {
                if !eo_obj.is_null() {
                    return None;
                }
                eo_obj = val;
            } else {
                return None;
            }
        }
        let varargs = &args[1..];
        if t.native {
            let f = core_nd(py, args[0])?;
            let edge_order = if eo_obj.is_null() {
                1
            } else {
                usize::try_from(integer(eo_obj)?).ok()?
            };
            let axes = gradient_axes(axis_obj, f.ndim())?;
            if axes.is_empty() {
                return Some(tuple(Vec::new()));
            }
            let spacing = if varargs.is_empty() {
                vec![Spacing::Uniform(1.0); axes.len()]
            } else if varargs.len() == 1
                && let Some(dx) = core_f64(py, varargs[0])
            {
                vec![Spacing::Uniform(dx); axes.len()]
            } else if varargs.len() == axes.len() {
                let one = |v| match core_f64(py, v) {
                    Some(dx) => Some(Spacing::Uniform(dx)),
                    None => core_f64s(py, v).map(Spacing::Coords),
                };
                varargs.iter().map(|&v| one(v)).collect::<Option<_>>()?
            } else {
                return None;
            };
            let (result, errors) = watched_core(py, true, f.len(), || {
                extra_dyn::gradient(&f, &spacing, &axes, edge_order)
            });
            let mut result = result.ok()?;
            // As below: flags with only finite numbers out had nothing to warn about.
            let finite =
                |a: &DynArray| extra_dyn::f64s(a).is_ok_and(|v| v.iter().all(|x| x.is_finite()));
            if errors != 0 && !result.iter().all(finite) {
                return None;
            }
            return if result.len() == 1 {
                core_result(py, Ok(result.pop()?), false)
            } else {
                core_tuple(py, Ok(result), None)
            };
        }
        let mut f = array(t, args[0])?;
        if f.kind == Kind::Bool {
            return None;
        }
        let edge_order = if eo_obj.is_null() {
            1usize
        } else {
            let eo = integer(eo_obj)?;
            if eo != 1 && eo != 2 {
                return None;
            }
            eo as usize
        };

        let axes = gradient_axes(axis_obj, f.ndim)?;
        if axes.is_empty() {
            return Some(tuple(Vec::new()));
        }

        let mut spacings = Vec::with_capacity(axes.len());
        if varargs.is_empty() {
            for _ in 0..axes.len() {
                spacings.push(ParsedSpacing::Uniform(1.0));
            }
        } else if varargs.len() == 1 && scalar_f64(py, t, varargs[0]).is_some() {
            let dx = scalar_f64(py, t, varargs[0])?;
            for _ in 0..axes.len() {
                spacings.push(ParsedSpacing::Uniform(dx));
            }
        } else if varargs.len() == axes.len() {
            for (&ax, &arg) in axes.iter().zip(varargs.iter()) {
                if let Some(dx) = scalar_f64(py, t, arg) {
                    spacings.push(ParsedSpacing::Uniform(dx));
                } else {
                    let coords = vec_f64(py, t, arg)?;
                    if coords.len() != f.shape[ax] {
                        return None;
                    }
                    spacings.push(ParsedSpacing::Coords(coords));
                }
            }
        } else {
            return None;
        }

        for &ax in &axes {
            if f.shape[ax] <= edge_order {
                return None;
            }
        }

        let out_kind = if f.kind == Kind::F32 {
            Kind::F32
        } else {
            Kind::F64
        };
        let shape = f.shape().to_vec();
        let orig_strides = f.elements(&shape);
        let order = memory_order(&shape, &[&orig_strides[..shape.len()]])?;
        f.convert(out_kind);
        let f_strides = f.elements(&shape);
        let total: usize = shape.iter().product();

        let mut results = Vec::with_capacity(axes.len());
        for (&ax, sp) in axes.iter().zip(spacings.iter()) {
            let new = new_array(py, t, out_kind.type_num(), &shape, order);
            if new.is_null() {
                for r in results {
                    ffi::Py_DECREF(r);
                }
                return Some(null_mut());
            }
            let errors = watched(py, out_kind, total, || match out_kind {
                Kind::F32 => {
                    let (out, so) = target::<f32>(new);
                    let coords_f32: Vec<f32>;
                    let gs = match sp {
                        ParsedSpacing::Uniform(dx) => GradientSpacing::Uniform(*dx as f32),
                        ParsedSpacing::Coords(c) => {
                            coords_f32 = c.iter().map(|&v| v as f32).collect();
                            GradientSpacing::Coords(&coords_f32)
                        }
                    };
                    let _ = raw::gradient_rows::<f32>(
                        &shape,
                        ax,
                        gs,
                        edge_order,
                        (f.data().cast(), &f_strides[..shape.len()]),
                        (out, &so[..shape.len()]),
                    );
                }
                _ => {
                    let (out, so) = target::<f64>(new);
                    let gs = match sp {
                        ParsedSpacing::Uniform(dx) => GradientSpacing::Uniform(*dx),
                        ParsedSpacing::Coords(c) => GradientSpacing::Coords(c),
                    };
                    let _ = raw::gradient_rows::<f64>(
                        &shape,
                        ax,
                        gs,
                        edge_order,
                        (f.data().cast(), &f_strides[..shape.len()]),
                        (out, &so[..shape.len()]),
                    );
                }
            });
            // Rust lets LLVM work out the formulas of both edge orders and keep one, which raises
            // flags that NumPy never would. With only finite numbers out there was nothing to warn
            // about; otherwise NumPy computes it again, with its own warnings.
            // ponytail: an overflow that still ends finite (x / inf) goes unreported.
            let finite = || match out_kind {
                Kind::F32 => std::slice::from_raw_parts(target::<f32>(new).0, total)
                    .iter()
                    .all(|x| x.is_finite()),
                _ => std::slice::from_raw_parts(target::<f64>(new).0, total)
                    .iter()
                    .all(|x| x.is_finite()),
            };
            if errors != 0 && !finite() {
                ffi::Py_DECREF(new);
                for r in results {
                    ffi::Py_DECREF(r);
                }
                return None;
            }
            results.push(new);
        }

        if results.len() == 1 {
            Some(results.pop().unwrap())
        } else {
            Some(tuple(results))
        }
    }
}

// ---------------------------------------------------------------------------
// 4. trapezoid
// ---------------------------------------------------------------------------

/// `numpy.trapezoid(y, x=None, dx=1.0, axis=-1)`
pub unsafe fn trapezoid(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe {
        let [y_obj, x_obj, dx_obj, axis_obj] =
            arguments([c"y", c"x", c"dx", c"axis"], 4, args, named)?;
        if t.native {
            let y = core_nd(py, y_obj)?;
            let axis = core_axis(axis_obj, y.ndim())?;
            let dx = if dx_obj.is_null() {
                CoreValue::Float(1.0)
            } else {
                Nums::default().value(py, dx_obj)?
            };
            let x_obj = none_is_null(x_obj);
            let x = if x_obj.is_null() {
                None
            } else {
                Some(core_nd(py, x_obj)?)
            };
            let done = watched_core(py, true, y.len(), || {
                extra_dyn::trapezoid(&y, x.as_ref(), dx.arg(), axis)
            });
            return core_reported(py, t, c"trapezoid", done, &Nums::default(), true);
        }
        let mut y = array(t, y_obj)?;
        let axis = if axis_obj.is_null() {
            position(-1, y.ndim)?
        } else {
            position(integer(axis_obj)?, y.ndim)?
        };
        let dx_val = if dx_obj.is_null() {
            1.0
        } else {
            scalar_f64(py, t, dx_obj)?
        };
        let dx_is_f64 = if dx_obj.is_null() {
            false
        } else {
            let op = Operand::new(py, t, dx_obj)?;
            op.weight == Weight::Typed && op.kind != Kind::F32
        };

        let x_obj = none_is_null(x_obj);
        let mut x_op = if !x_obj.is_null() {
            Some(array(t, x_obj)?)
        } else {
            None
        };
        if y.kind == Kind::Bool || x_op.as_ref().is_some_and(|x| x.kind == Kind::Bool) {
            return None;
        }
        let out_kind = if y.kind == Kind::F32
            && !dx_is_f64
            && x_op.as_ref().is_none_or(|x| x.kind == Kind::F32)
        {
            Kind::F32
        } else {
            Kind::F64
        };

        let y_shape = y.shape().to_vec();
        let mut x_strides_buf = [0isize; MAX_NDIM];
        if let Some(x) = &mut x_op {
            if x.ndim == 1 {
                if x.shape[0] != y_shape[axis] {
                    return None;
                }
                x.convert(out_kind);
                x_strides_buf[axis] = x.strides[0] / out_kind.size() as isize;
            } else {
                let (bshape, bndim) = broadcast_shape(&y_shape, x.shape()).ok()?;
                if &bshape[..bndim] != y_shape.as_slice() {
                    return None;
                }
                x.convert(out_kind);
                x_strides_buf =
                    broadcast_strides(x.shape(), &x.elements(x.shape())[..x.ndim], &y_shape)
                        .ok()?;
            }
        }
        y.convert(out_kind);
        let y_strides = y.elements(&y_shape);

        let out_shape: Vec<usize> = y_shape
            .iter()
            .enumerate()
            .filter(|&(i, _)| i != axis)
            .map(|(_, &s)| s)
            .collect();
        let mut scalar_buf = 0u64;
        let (new, out_ptr, out_strides) = if out_shape.is_empty() {
            (
                null_mut(),
                (&raw mut scalar_buf).cast::<u8>(),
                vec![0isize; y_shape.len()],
            )
        } else {
            let new = new_array(py, t, out_kind.type_num(), &out_shape, 0);
            if new.is_null() {
                return Some(new);
            }
            let f = crate::array::of(new);
            let mut s = Vec::with_capacity(y_shape.len());
            let mut k = 0;
            for i in 0..y_shape.len() {
                if i == axis {
                    s.push(0);
                } else {
                    s.push(*f.strides.add(k) / out_kind.size() as isize);
                    k += 1;
                }
            }
            (new, f.data.cast::<u8>(), s)
        };

        let errors = watched(py, out_kind, y_shape.iter().product(), || match out_kind {
            Kind::F32 => {
                let x_arg = x_op
                    .as_ref()
                    .map(|x| (x.data().cast::<f32>(), &x_strides_buf[..y_shape.len()]));
                raw::trapezoid_rows::<f32>(
                    &y_shape,
                    axis,
                    (y.data().cast(), &y_strides[..y_shape.len()]),
                    x_arg,
                    dx_val as f32,
                    (out_ptr.cast(), &out_strides),
                );
            }
            _ => {
                let x_arg = x_op
                    .as_ref()
                    .map(|x| (x.data().cast::<f64>(), &x_strides_buf[..y_shape.len()]));
                raw::trapezoid_rows::<f64>(
                    &y_shape,
                    axis,
                    (y.data().cast(), &y_strides[..y_shape.len()]),
                    x_arg,
                    dx_val,
                    (out_ptr.cast(), &out_strides),
                );
            }
        });
        if new.is_null() {
            if errors != 0 && (t.report)(c"trapezoid".as_ptr(), errors) < 0 {
                return Some(null_mut());
            }
            return Some(new_scalar(py, out_kind.type_num(), out_ptr));
        }
        report_if_err(py, t, c"trapezoid", errors, new)
    }
}

// ---------------------------------------------------------------------------
// 5. convolve & 6. correlate
// ---------------------------------------------------------------------------

unsafe fn conv_corr(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
    is_convolve: bool,
) -> Output {
    unsafe {
        let [a_obj, v_obj, mode_obj] = arguments([c"a", c"v", c"mode"], 3, args, named)?;
        let mode = if mode_obj.is_null() {
            if is_convolve {
                ConvolveMode::Full
            } else {
                ConvolveMode::Valid
            }
        } else if is_text(mode_obj, &[c"full"]) {
            ConvolveMode::Full
        } else if is_text(mode_obj, &[c"same"]) {
            ConvolveMode::Same
        } else if is_text(mode_obj, &[c"valid"]) {
            ConvolveMode::Valid
        } else {
            return None;
        };
        let cname = if is_convolve {
            c"convolve"
        } else {
            c"correlate"
        };
        if t.native {
            let mut nums = Nums::default();
            let (a, v) = (nums.value(py, a_obj)?, nums.value(py, v_obj)?);
            let len = |x: &CoreValue| match x {
                CoreValue::Array(a) => a.len(),
                _ => 1,
            };
            let done = watched_core(py, true, len(&a) * len(&v), || {
                if is_convolve {
                    extra_dyn::convolve(a.arg(), v.arg(), mode)
                } else {
                    extra_dyn::correlate(a.arg(), v.arg(), mode)
                }
            });
            return core_reported(py, t, cname, done, &nums, false);
        }

        let mut a = Operand::new(py, t, a_obj)?;
        let mut v = Operand::new(py, t, v_obj)?;
        if a.ndim > 1 || v.ndim > 1 {
            return None;
        }
        if a.ndim == 0 {
            a.flatten();
        }
        if v.ndim == 0 {
            v.flatten();
        }
        let (n, m) = (a.shape[0], v.shape[0]);
        if n == 0 || m == 0 {
            return None;
        }
        let (kind, type_num) = common(Op::Multiply, &[a, v])?;
        let mut a = Operand::new(py, t, a_obj)?;
        let mut v = Operand::new(py, t, v_obj)?;
        if a.ndim == 0 {
            a.flatten();
        }
        if v.ndim == 0 {
            v.flatten();
        }
        a.settle(kind)?;
        v.settle(kind)?;
        a.convert(kind);
        v.convert(kind);

        let out_len = raw::correlate_len(n, m, mode);
        let new = new_array(py, t, type_num, &[out_len], 0);
        if new.is_null() {
            return Some(new);
        }
        let sa = a.strides[0] / kind.size() as isize;
        let sv = v.strides[0] / kind.size() as isize;
        let errors = watched(py, kind, n * m, || {
            with_type!(kind, T => {
                let out = target::<T>(new).0;
                if is_convolve {
                    raw::convolve_raw::<T>((a.data().cast(), n, sa), (v.data().cast(), m, sv), mode, out);
                } else {
                    raw::correlate_raw::<T>((a.data().cast(), n, sa), (v.data().cast(), m, sv), mode, out);
                }
            });
        });
        report_if_err(py, t, cname, errors, new)
    }
}

/// `numpy.convolve(a, v, mode='full')`
pub unsafe fn convolve(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe { conv_corr(py, t, args, named, true) }
}

/// `numpy.correlate(a, v, mode='valid')`
pub unsafe fn correlate(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe { conv_corr(py, t, args, named, false) }
}

// ---------------------------------------------------------------------------
// 7. interp
// ---------------------------------------------------------------------------

/// `numpy.interp(x, xp, fp, left=None, right=None, period=None)`
pub unsafe fn interp(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let names = [c"x", c"xp", c"fp", c"left", c"right", c"period"];
        let [x_obj, xp_obj, fp_obj, left_obj, right_obj, period_obj] =
            arguments(names, 6, args, named)?;
        if t.native {
            let (xp, fp) = (core_f64s(py, xp_obj)?, core_f64s(py, fp_obj)?);
            let left = core_opt_f64(py, left_obj)?;
            let right = core_opt_f64(py, right_obj)?;
            let period = core_opt_f64(py, period_obj)?;
            let x = Nums::default().value(py, x_obj)?;
            let len = match &x {
                CoreValue::Array(a) => a.len(),
                _ => 1,
            };
            let done = watched_core(py, true, len, || {
                extra_dyn::interp(x.arg(), &xp, &fp, left, right, period)
            });
            return core_reported(py, t, c"interp", done, &Nums::default(), true);
        }
        let xp = vec_f64(py, t, xp_obj)?;
        let fp = vec_f64(py, t, fp_obj)?;
        if xp.is_empty() || xp.len() != fp.len() {
            return None;
        }
        let left = opt_scalar_f64(py, t, left_obj)?;
        let right = opt_scalar_f64(py, t, right_obj)?;
        let period = opt_scalar_f64(py, t, period_obj)?;
        if let Some(p) = period
            && (p == 0.0 || !p.is_finite())
        {
            return None;
        }
        let mut x = Operand::new(py, t, x_obj)?;
        x.settle(Kind::F64)?;
        x.convert(Kind::F64);
        let shape = x.shape().to_vec();
        let x_strides = x.elements(&shape);

        let (xp_use, fp_use, l_use, r_use) = if let Some(p) = period {
            let (xp_p, fp_p) = raw::prepare_periodic_interp(&xp, &fp, p).ok()?;
            let l = fp_p[0];
            let r = *fp_p.last()?;
            (xp_p, fp_p, l, r)
        } else {
            let l = left.unwrap_or(fp[0]);
            let r = right.unwrap_or(*fp.last()?);
            (xp, fp, l, r)
        };

        let mut scalar_buf = 0.0f64;
        let (new, out_ptr, out_strides) = if x.ndim == 0 {
            (null_mut(), &raw mut scalar_buf, [0isize; MAX_NDIM])
        } else {
            let new = new_array(py, t, Kind::F64.type_num(), &shape, 0);
            if new.is_null() {
                return Some(new);
            }
            let (out, so) = target::<f64>(new);
            (new, out, so)
        };

        let errors = watched(py, Kind::F64, shape.iter().product(), || {
            if let Some(p) = period {
                let p_abs = p.abs();
                let mut x_mod = vec![0.0f64; shape.iter().product::<usize>().max(1)];
                let c_s = c_strides(&shape);
                numers::raw::unary::<f64, f64>(
                    &shape,
                    (x.data().cast(), &x_strides[..shape.len()]),
                    (x_mod.as_mut_ptr(), &c_s[..shape.len()]),
                    |v| v.rem_euclid(p_abs),
                );
                raw::interp_raw(
                    &xp_use,
                    &fp_use,
                    l_use,
                    r_use,
                    &shape,
                    (x_mod.as_ptr(), &c_s[..shape.len()]),
                    (out_ptr, &out_strides[..shape.len()]),
                );
            } else {
                raw::interp_raw(
                    &xp_use,
                    &fp_use,
                    l_use,
                    r_use,
                    &shape,
                    (x.data().cast(), &x_strides[..shape.len()]),
                    (out_ptr, &out_strides[..shape.len()]),
                );
            }
        });
        if new.is_null() {
            if errors != 0 && (t.report)(c"interp".as_ptr(), errors) < 0 {
                return Some(null_mut());
            }
            return Some(new_scalar(py, Kind::F64.type_num(), out_ptr.cast()));
        }
        report_if_err(py, t, c"interp", errors, new)
    }
}

// ---------------------------------------------------------------------------
// 8. cov & 9. corrcoef
// ---------------------------------------------------------------------------

unsafe fn cov_dtype_kind(py: Python<'_>, t: &Types, dtype_obj: *mut PyObject) -> Option<Kind> {
    let dtype_obj = none_is_null(dtype_obj);
    if dtype_obj.is_null() {
        return Some(Kind::F64);
    }
    let matches = |k: Kind| unsafe {
        let tn = k.type_num();
        is_dtype(py, dtype_obj, tn)
            || dtype_obj == t.scalars[tn as usize].cast()
            || (k == Kind::F64 && dtype_obj == (&raw mut ffi::PyFloat_Type).cast())
    };
    if matches(Kind::F64) {
        Some(Kind::F64)
    } else if matches(Kind::F32) {
        Some(Kind::F32)
    } else {
        None
    }
}

/// `dtype=` of `cov` and `corrcoef` for the core.
unsafe fn core_float_dtype(py: Python<'_>, t: &Types, obj: *mut PyObject) -> Option<DType> {
    Some(match unsafe { cov_dtype_kind(py, t, obj)? } {
        Kind::F32 => DType::F32,
        _ => DType::F64,
    })
}

unsafe fn to_f32_or_f64_array<T: Float>(op: &Operand) -> Option<Array<T>> {
    let shape = op.shape();
    let v = unsafe { array_to_f64_vec(op) };
    let data: Vec<T> = v.into_iter().map(T::from_f64).collect();
    Array::from_vec(data, shape).ok()
}

/// `numpy.cov(m, y=None, rowvar=True, bias=False, ddof=None, fweights=None, aweights=None, *, dtype=None)`
pub unsafe fn cov(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let names = [
            c"m",
            c"y",
            c"rowvar",
            c"bias",
            c"ddof",
            c"fweights",
            c"aweights",
            c"dtype",
        ];
        let [
            m_obj,
            y_obj,
            rowvar_obj,
            bias_obj,
            ddof_obj,
            fw_obj,
            aw_obj,
            dtype_obj,
        ] = arguments(names, 7, args, named)?;
        let rowvar = if rowvar_obj.is_null() {
            true
        } else {
            flag(rowvar_obj)?
        };
        let bias = flag(none_is_null(bias_obj))?;
        let ddof_obj = none_is_null(ddof_obj);
        let ddof: isize = if ddof_obj.is_null() {
            if bias { 0 } else { 1 }
        } else {
            isize::try_from(integer(ddof_obj)?).ok()?
        };
        let y_obj = none_is_null(y_obj);
        if t.native {
            let m = core_nd(py, m_obj)?;
            let y = if y_obj.is_null() {
                None
            } else {
                Some(core_nd(py, y_obj)?)
            };
            let (fw, aw) = (core_opt_f64s(py, fw_obj)?, core_opt_f64s(py, aw_obj)?);
            let dtype = core_float_dtype(py, t, dtype_obj)?;
            let result = core_run(py, m.len(), || {
                extra_dyn::cov(
                    &m,
                    y.as_ref(),
                    rowvar,
                    ddof,
                    fw.as_deref(),
                    aw.as_deref(),
                    dtype,
                )
            });
            return core_result(py, result, false);
        }
        let m_op = array(t, m_obj)?;
        if m_op.ndim > 2 {
            return None;
        }
        let y_op = if !y_obj.is_null() {
            let op = array(t, y_obj)?;
            if op.ndim > 2 {
                return None;
            }
            Some(op)
        } else {
            None
        };
        let fw = if !none_is_null(fw_obj).is_null() {
            Some(vec_f64(py, t, fw_obj)?)
        } else {
            None
        };
        let aw = if !none_is_null(aw_obj).is_null() {
            Some(vec_f64(py, t, aw_obj)?)
        } else {
            None
        };
        let kind = cov_dtype_kind(py, t, dtype_obj)?;

        match kind {
            Kind::F32 => {
                let m_arr = to_f32_or_f64_array::<f32>(&m_op)?;
                let y_arr = y_op.as_ref().and_then(|y| to_f32_or_f64_array::<f32>(y));
                let fw32: Option<Vec<f32>> = fw.map(|v| v.into_iter().map(|x| x as f32).collect());
                let aw32: Option<Vec<f32>> = aw.map(|v| v.into_iter().map(|x| x as f32).collect());
                let (mat, squeeze) = numers::raw::cov_matrix(
                    &m_arr,
                    y_arr.as_ref(),
                    rowvar,
                    ddof,
                    fw32.as_deref(),
                    aw32.as_deref(),
                )
                .ok()?;
                let out_shape = if squeeze { &[][..] } else { mat.shape() };
                let new = new_out_array(py, t, kind.type_num(), out_shape, 0);
                if !new.is_null() {
                    let out = target::<f32>(new).0;
                    out.copy_from_nonoverlapping(mat.as_slice().as_ptr(), mat.as_slice().len());
                }
                Some(new)
            }
            _ => {
                let m_arr = to_f32_or_f64_array::<f64>(&m_op)?;
                let y_arr = y_op.as_ref().and_then(|y| to_f32_or_f64_array::<f64>(y));
                let (mat, squeeze) = numers::raw::cov_matrix(
                    &m_arr,
                    y_arr.as_ref(),
                    rowvar,
                    ddof,
                    fw.as_deref(),
                    aw.as_deref(),
                )
                .ok()?;
                let out_shape = if squeeze { &[][..] } else { mat.shape() };
                let new = new_out_array(py, t, kind.type_num(), out_shape, 0);
                if !new.is_null() {
                    let out = target::<f64>(new).0;
                    out.copy_from_nonoverlapping(mat.as_slice().as_ptr(), mat.as_slice().len());
                }
                Some(new)
            }
        }
    }
}

/// `numpy.corrcoef(x, y=None, rowvar=True, bias=np._NoValue, ddof=np._NoValue, *, dtype=None)`
pub unsafe fn corrcoef(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let names = [c"x", c"y", c"rowvar", c"bias", c"ddof", c"dtype"];
        let [x_obj, y_obj, rowvar_obj, bias_obj, ddof_obj, dtype_obj] =
            arguments(names, 5, args, named)?;
        if !bias_obj.is_null() || !ddof_obj.is_null() {
            return None; // NumPy emits DeprecationWarning
        }
        let y_obj = none_is_null(y_obj);
        if t.native {
            let x = core_nd(py, x_obj)?;
            let y = if y_obj.is_null() {
                None
            } else {
                Some(core_nd(py, y_obj)?)
            };
            let rowvar = rowvar_obj.is_null() || flag(rowvar_obj)?;
            let dtype = core_float_dtype(py, t, dtype_obj)?;
            let (result, errors) = watched_core(py, true, x.len(), || {
                extra_dyn::corrcoef(&x, y.as_ref(), rowvar, dtype)
            });
            if errors != 0 {
                return None; // NumPy warns
            }
            return core_result(py, result, true);
        }
        let x_op = array(t, x_obj)?;
        if x_op.ndim > 2 {
            return None;
        }
        let y_op = if !y_obj.is_null() {
            let op = array(t, y_obj)?;
            if op.ndim > 2 {
                return None;
            }
            Some(op)
        } else {
            None
        };
        let rowvar = if rowvar_obj.is_null() {
            true
        } else {
            flag(rowvar_obj)?
        };
        let kind = cov_dtype_kind(py, t, dtype_obj)?;

        match kind {
            Kind::F32 => {
                let x_arr = to_f32_or_f64_array::<f32>(&x_op)?;
                let y_arr = y_op.as_ref().and_then(|y| to_f32_or_f64_array::<f32>(y));
                let mut res = None;
                let errors = watched(py, Kind::F32, x_arr.as_slice().len(), || {
                    res = numers::corrcoef(&x_arr, y_arr.as_ref(), rowvar).ok();
                });
                let res = res?;
                if errors != 0 {
                    return None;
                }
                if res.shape().is_empty() {
                    let mut val = res.as_slice()[0];
                    return Some(new_scalar(py, kind.type_num(), (&raw mut val).cast()));
                }
                let new = new_array(py, t, kind.type_num(), res.shape(), 0);
                if !new.is_null() {
                    let out = target::<f32>(new).0;
                    out.copy_from_nonoverlapping(res.as_slice().as_ptr(), res.as_slice().len());
                }
                Some(new)
            }
            _ => {
                let x_arr = to_f32_or_f64_array::<f64>(&x_op)?;
                let y_arr = y_op.as_ref().and_then(|y| to_f32_or_f64_array::<f64>(y));
                let mut res = None;
                let errors = watched(py, Kind::F64, x_arr.as_slice().len(), || {
                    res = numers::corrcoef(&x_arr, y_arr.as_ref(), rowvar).ok();
                });
                let res = res?;
                if errors != 0 {
                    return None;
                }
                if res.shape().is_empty() {
                    let mut val = res.as_slice()[0];
                    return Some(new_scalar(py, kind.type_num(), (&raw mut val).cast()));
                }
                let new = new_array(py, t, kind.type_num(), res.shape(), 0);
                if !new.is_null() {
                    let out = target::<f64>(new).0;
                    out.copy_from_nonoverlapping(res.as_slice().as_ptr(), res.as_slice().len());
                }
                Some(new)
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 10. digitize
// ---------------------------------------------------------------------------

/// `numpy.digitize(x, bins, right=False)`
pub unsafe fn digitize(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let [x_obj, bins_obj, right_obj] = arguments([c"x", c"bins", c"right"], 3, args, named)?;
        let right = flag(none_is_null(right_obj))?;
        if t.native {
            let (x, bins) = (Nums::default().value(py, x_obj)?, core_arr(py, bins_obj)?);
            let len = match &x {
                CoreValue::Array(a) => a.len(),
                _ => 1,
            };
            let result = core_run(py, len, || extra_dyn::digitize(x.arg(), &bins, right));
            return core_result(py, result, true);
        }
        let mut x = Operand::new(py, t, x_obj)?;
        let mut bins = array(t, bins_obj)?;
        if bins.ndim != 1 || bins.shape[0] == 0 {
            return None;
        }
        let (kind, _) = common(Op::LessEqual, &[x, bins])?;
        x = Operand::new(py, t, x_obj)?;
        bins = array(t, bins_obj)?;
        x.settle(kind)?;
        bins.settle(kind)?;
        x.convert(kind);
        bins.convert(kind);
        bins.flatten();

        let shape = x.shape().to_vec();
        let x_strides = x.elements(&shape);
        let nb = bins.shape[0];
        let mut scalar_buf = 0usize;
        let (new, out_ptr, out_strides) = if x.ndim == 0 {
            (null_mut(), &raw mut scalar_buf, [0isize; MAX_NDIM])
        } else {
            let new = new_array(py, t, Kind::POSITION.type_num(), &shape, 0);
            if new.is_null() {
                return Some(new);
            }
            let (out, so) = target::<usize>(new);
            (new, out, so)
        };

        let mut ok = false;
        watched(py, Kind::Bool, shape.iter().product(), || {
            with_type!(kind, T => {
                let b = std::slice::from_raw_parts(bins.data().cast::<T>(), nb);
                ok = raw::digitize_raw::<T>(
                    b,
                    right,
                    &shape,
                    (x.data().cast(), &x_strides[..shape.len()]),
                    (out_ptr, &out_strides[..shape.len()]),
                )
                .is_ok();
            });
        });
        if !ok {
            if !new.is_null() {
                ffi::Py_DECREF(new);
            }
            return None;
        }
        if new.is_null() {
            return Some(new_scalar(py, Kind::POSITION.type_num(), out_ptr.cast()));
        }
        Some(new)
    }
}

// ---------------------------------------------------------------------------
// 11. histogram_bin_edges, 12. histogram2d, 13. histogramdd
// ---------------------------------------------------------------------------

enum BinArg {
    Count(usize),
    Auto,
    Fd,
    Doane,
    Scott,
    Stone,
    Rice,
    Sturges,
    Sqrt,
    Edges(Vec<f64>, Option<c_int>),
}

impl BinArg {
    fn as_hist_bins<'a, T: Float>(&'a self, buf: &'a mut Vec<T>) -> HistBins<'a, T> {
        match self {
            Self::Count(k) => HistBins::Count(*k),
            Self::Auto => HistBins::Auto,
            Self::Fd => HistBins::Fd,
            Self::Doane => HistBins::Doane,
            Self::Scott => HistBins::Scott,
            Self::Stone => HistBins::Stone,
            Self::Rice => HistBins::Rice,
            Self::Sturges => HistBins::Sturges,
            Self::Sqrt => HistBins::Sqrt,
            Self::Edges(v, _) => {
                *buf = v.iter().copied().map(T::from_f64).collect();
                HistBins::Edges(buf.as_slice())
            }
        }
    }
}

/// `bins=` for the core: a count or rule, edges given as numbers, or an array of edges.
#[derive(Clone)]
enum CoreBins {
    Rule(HistBins<'static, f64>),
    Edges(Vec<f64>),
    Array(DynArray, c_int),
}

impl CoreBins {
    /// As one of [`histogramdd`]'s bins: `None` for an array, kept in its type there.
    fn dd(&self) -> Option<HistBins<'_, f64>> {
        match self {
            CoreBins::Rule(r) => Some(*r),
            CoreBins::Edges(v) => Some(HistBins::Edges(v)),
            CoreBins::Array(..) => None,
        }
    }
}

const RULES: [(&CStr, HistBins<'static, f64>); 8] = [
    (c"auto", HistBins::Auto),
    (c"fd", HistBins::Fd),
    (c"doane", HistBins::Doane),
    (c"scott", HistBins::Scott),
    (c"stone", HistBins::Stone),
    (c"rice", HistBins::Rice),
    (c"sturges", HistBins::Sturges),
    (c"sqrt", HistBins::Sqrt),
];

unsafe fn core_bins(py: Python<'_>, obj: *mut PyObject) -> Option<CoreBins> {
    unsafe {
        if obj.is_null() {
            return Some(CoreBins::Rule(HistBins::Count(10)));
        }
        if ffi::PyUnicode_CheckExact(obj) != 0 {
            let &(_, rule) = RULES.iter().find(|(name, _)| is_text(obj, &[name]))?;
            return Some(CoreBins::Rule(rule));
        }
        if let Some(k) = integer(obj) {
            return (k >= 1).then_some(CoreBins::Rule(HistBins::Count(k as usize)));
        }
        if ffi::PyList_CheckExact(obj) != 0 || ffi::PyTuple_CheckExact(obj) != 0 {
            return core_f64s(py, obj).map(CoreBins::Edges);
        }
        let (a, num) = core_any(py, obj)?;
        (a.ndim() == 1).then_some(CoreBins::Array(a, num))
    }
}

/// `range=` of one axis for the core.
unsafe fn core_range(py: Python<'_>, obj: *mut PyObject) -> Option<Option<(f64, f64)>> {
    match unsafe { core_opt_f64s(py, obj)? } {
        None => Some(None),
        Some(v) if v.len() == 2 => Some(Some((v[0], v[1]))),
        Some(_) => None,
    }
}

/// `range=` of `d` axes for the core.
unsafe fn core_ranges(
    py: Python<'_>,
    obj: *mut PyObject,
    d: usize,
) -> Option<Option<Vec<(f64, f64)>>> {
    unsafe {
        let obj = none_is_null(obj);
        if obj.is_null() {
            return Some(None);
        }
        let elems = items(obj)?;
        if elems.len() != d {
            return None;
        }
        elems
            .into_iter()
            .map(|el| core_range(py, el)?)
            .collect::<Option<_>>()
            .map(Some)
    }
}

/// `numpy.histogramdd` in the core, of `samples` and parsed arguments, as `(hist, edges)`.
unsafe fn core_histogramdd(
    py: Python<'_>,
    samples: &[DynArray],
    bins: &[CoreBins],
    range_obj: *mut PyObject,
    density_obj: *mut PyObject,
    weights_obj: *mut PyObject,
) -> Option<(DynArray, Vec<DynArray>)> {
    unsafe {
        let hb = bins.iter().map(CoreBins::dd).collect::<Option<Vec<_>>>()?;
        let ranges = core_ranges(py, range_obj, samples.len())?;
        let density = flag(none_is_null(density_obj))?;
        let weights = core_opt_f64s(py, weights_obj)?;
        let len = samples.iter().map(DynArray::len).sum();
        core_run(py, len, || {
            extra_dyn::histogramdd(samples, &hb, ranges.as_deref(), density, weights.as_deref())
        })
        .ok()
    }
}

unsafe fn parse_bin_arg(py: Python<'_>, t: &Types, obj: *mut PyObject) -> Option<BinArg> {
    unsafe {
        if obj.is_null() {
            return Some(BinArg::Count(10));
        }
        if ffi::PyUnicode_CheckExact(obj) != 0 {
            return if is_text(obj, &[c"auto"]) {
                Some(BinArg::Auto)
            } else if is_text(obj, &[c"fd"]) {
                Some(BinArg::Fd)
            } else if is_text(obj, &[c"doane"]) {
                Some(BinArg::Doane)
            } else if is_text(obj, &[c"scott"]) {
                Some(BinArg::Scott)
            } else if is_text(obj, &[c"stone"]) {
                Some(BinArg::Stone)
            } else if is_text(obj, &[c"rice"]) {
                Some(BinArg::Rice)
            } else if is_text(obj, &[c"sturges"]) {
                Some(BinArg::Sturges)
            } else if is_text(obj, &[c"sqrt"]) {
                Some(BinArg::Sqrt)
            } else {
                None
            };
        }
        if let Some(k) = integer(obj) {
            return (k >= 1).then_some(BinArg::Count(k as usize));
        }
        let type_num = fields(t, obj).and_then(|_| array(t, obj).map(|op| op.type_num));
        let edges = operand_1d_or_list(py, t, obj)?;
        Some(BinArg::Edges(edges, type_num))
    }
}

unsafe fn parse_range_pair(
    py: Python<'_>,
    t: &Types,
    obj: *mut PyObject,
) -> Option<Option<(f64, f64)>> {
    let obj = none_is_null(obj);
    if obj.is_null() {
        return Some(None);
    }
    let vals = unsafe { vec_f64(py, t, obj)? };
    if vals.len() != 2 {
        return None;
    }
    Some(Some((vals[0], vals[1])))
}

/// `numpy.histogram_bin_edges(a, bins=10, range=None, weights=None)`
pub unsafe fn histogram_bin_edges(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe {
        let [a_obj, bins_obj, range_obj, weights_obj] =
            arguments([c"a", c"bins", c"range", c"weights"], 4, args, named)?;
        if t.native {
            let a = core_nd(py, a_obj)?;
            if !none_is_null(weights_obj).is_null() {
                return None;
            }
            let bins = core_bins(py, bins_obj)?;
            let mut num = Nums::default();
            let bins = match &bins {
                CoreBins::Rule(r) => Bins::Rule(*r),
                CoreBins::Edges(v) => Bins::Rule(HistBins::Edges(v)),
                CoreBins::Array(e, n) => {
                    num.seen.push((e.dtype(), *n));
                    Bins::Array(e)
                }
            };
            let range = core_range(py, range_obj)?;
            let result = core_run(py, a.len(), || {
                extra_dyn::histogram_bin_edges(&a, bins, range)
            });
            return num.result(py, result, false);
        }
        let a_op = array(t, a_obj)?;
        if a_op.kind == Kind::Bool || !none_is_null(weights_obj).is_null() {
            return None;
        }
        let bin_arg = parse_bin_arg(py, t, bins_obj)?;
        if let BinArg::Edges(ref v, orig_type) = bin_arg {
            if v.windows(2)
                .any(|w| w[0] > w[1] || w[0].is_nan() || w[1].is_nan())
                || v.last().is_some_and(|x| x.is_nan())
            {
                return None;
            }
            if let Some(orig_num) = orig_type {
                let kind = Kind::from_type_num(orig_num)?;
                let mut src = array(t, bins_obj)?;
                src.flatten();
                let new = new_array(py, t, orig_num, &[v.len()], 0);
                if !new.is_null() {
                    let s0 = src.strides[0] / kind.size() as isize;
                    with_type!(kind, T => {
                        let out = target::<T>(new).0;
                        raw::unary::<T, T>(
                            &[v.len()],
                            (src.data().cast(), &[s0]),
                            (out, &[1]),
                            |x| x,
                        );
                    });
                }
                return Some(new);
            }
            let new = new_array(py, t, Kind::F64.type_num(), &[v.len()], 0);
            if !new.is_null() {
                target::<f64>(new)
                    .0
                    .copy_from_nonoverlapping(v.as_ptr(), v.len());
            }
            return Some(new);
        }

        let range = parse_range_pair(py, t, range_obj)?;
        let out_kind = if a_op.kind == Kind::F32 {
            Kind::F32
        } else {
            Kind::F64
        };
        match out_kind {
            Kind::F32 => {
                let a_arr = to_f32_or_f64_array::<f32>(&a_op)?;
                let mut buf = Vec::new();
                let hb = bin_arg.as_hist_bins::<f32>(&mut buf);
                let r32 = range.map(|(lo, hi)| (lo as f32, hi as f32));
                let (edges, warn) =
                    numers::raw::histogram_bin_edges_checked(&a_arr, hb, r32).ok()?;
                if warn {
                    return None;
                }
                Some(row(
                    py,
                    t,
                    Kind::F32.type_num(),
                    edges.shape(),
                    edges.as_slice(),
                ))
            }
            _ => {
                let a_arr = to_f32_or_f64_array::<f64>(&a_op)?;
                let mut buf = Vec::new();
                let hb = bin_arg.as_hist_bins::<f64>(&mut buf);
                let (edges, warn) =
                    numers::raw::histogram_bin_edges_checked(&a_arr, hb, range).ok()?;
                if warn {
                    return None;
                }
                Some(row(
                    py,
                    t,
                    Kind::F64.type_num(),
                    edges.shape(),
                    edges.as_slice(),
                ))
            }
        }
    }
}

unsafe fn run_histogramdd(
    py: Python<'_>,
    t: &Types,
    sample_ops: Vec<Operand>,
    bin_args: Vec<BinArg>,
    ranges: Option<Vec<(f64, f64)>>,
    density: bool,
    weights: Option<Vec<f64>>,
) -> Option<(Array<f64>, Vec<*mut PyObject>)> {
    let d = sample_ops.len();
    if d == 0 || bin_args.len() != d {
        return None;
    }
    let mut coords_f64: Vec<Array<f64>> = Vec::with_capacity(d);
    let mut coord_kinds: Vec<Kind> = Vec::with_capacity(d);
    for op in &sample_ops {
        if op.ndim != 1 || op.kind == Kind::Bool {
            return None;
        }
        coord_kinds.push(if op.kind == Kind::F32 {
            Kind::F32
        } else {
            Kind::F64
        });
        coords_f64.push(unsafe { to_f32_or_f64_array::<f64>(op)? });
    }
    let views: Vec<View<'_, f64>> = coords_f64.iter().map(|a| a.view()).collect();
    let mut edge_bufs: Vec<Vec<f64>> = vec![Vec::new(); d];
    let hb: Vec<HistBins<'_, f64>> = bin_args
        .iter()
        .zip(edge_bufs.iter_mut())
        .map(|(b, buf)| {
            // histogramdd only accepts integer counts or 1d edges (not strings).
            match b {
                BinArg::Count(_) | BinArg::Edges(_, _) => b.as_hist_bins::<f64>(buf),
                _ => HistBins::Count(0), // triggers Err
            }
        })
        .collect();
    if density && coords_f64[0].as_slice().is_empty() {
        return None;
    }
    let (hist, edges_f64) =
        numers::histogramdd(&views, &hb, ranges.as_deref(), density, weights.as_deref()).ok()?;
    if density
        && hist
            .as_slice()
            .iter()
            .any(|x| x.is_nan() || x.is_infinite())
    {
        return None;
    }

    let mut py_edges = Vec::with_capacity(d);
    for (dim, ef) in edges_f64.iter().enumerate() {
        let obj = match (&bin_args[dim], coord_kinds[dim]) {
            (BinArg::Edges(_, Some(_)), _) => {
                // Keep float64 or let explicit array cast; fall back if non-f64 explicit edges?
                unsafe { row(py, t, Kind::F64.type_num(), ef.shape(), ef.as_slice()) }
            }
            (_, Kind::F32) => {
                let v32: Vec<f32> = ef.as_slice().iter().map(|&x| x as f32).collect();
                unsafe { row(py, t, Kind::F32.type_num(), ef.shape(), &v32) }
            }
            _ => unsafe { row(py, t, Kind::F64.type_num(), ef.shape(), ef.as_slice()) },
        };
        if obj.is_null() {
            for e in py_edges {
                unsafe { ffi::Py_DECREF(e) };
            }
            return None;
        }
        py_edges.push(obj);
    }
    Some((hist, py_edges))
}

unsafe fn parse_dd_ranges(
    py: Python<'_>,
    t: &Types,
    range_obj: *mut PyObject,
    d: usize,
) -> Option<Option<Vec<(f64, f64)>>> {
    let range_obj = none_is_null(range_obj);
    if range_obj.is_null() {
        return Some(None);
    }
    let elems = unsafe { items(range_obj)? };
    if elems.len() != d {
        return None;
    }
    let mut out = Vec::with_capacity(d);
    for el in elems {
        let r = unsafe { parse_range_pair(py, t, el)? }?;
        out.push(r);
    }
    Some(Some(out))
}

/// `numpy.histogram2d(x, y, bins=10, range=None, density=None, weights=None)`
pub unsafe fn histogram2d(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe {
        let names = [c"x", c"y", c"bins", c"range", c"density", c"weights"];
        let [x_obj, y_obj, bins_obj, range_obj, density_obj, weights_obj] =
            arguments(names, 6, args, named)?;
        if t.native {
            let (x, y) = (core_nd(py, x_obj)?, core_nd(py, y_obj)?);
            if x.ndim() != 1 || y.ndim() != 1 || x.len() != y.len() {
                return None;
            }
            let pair = if bins_obj.is_null()
                || (ffi::PyList_CheckExact(bins_obj) == 0 && ffi::PyTuple_CheckExact(bins_obj) == 0)
            {
                None
            } else {
                items(bins_obj).filter(|v| {
                    v.len() == 2
                        && (integer(v[0]).is_some()
                            || ffi::PyList_CheckExact(v[0]) != 0
                            || ffi::PyTuple_CheckExact(v[0]) != 0
                            || core_arr(py, v[0]).is_some())
                })
            };
            let bins = match pair {
                Some(v) => vec![core_bins(py, v[0])?, core_bins(py, v[1])?],
                None => vec![core_bins(py, bins_obj)?; 2],
            };
            let samples = [x, y];
            let (h, mut edges) =
                core_histogramdd(py, &samples, &bins, range_obj, density_obj, weights_obj)?;
            let ey = edges.pop()?;
            let ex = edges.pop()?;
            return core_tuple(py, Ok(vec![h, ex, ey]), None);
        }
        let x = array(t, x_obj)?;
        let y = array(t, y_obj)?;
        if x.ndim != 1 || y.ndim != 1 || x.shape[0] != y.shape[0] {
            return None;
        }
        let bin_args = if bins_obj.is_null() {
            vec![BinArg::Count(10), BinArg::Count(10)]
        } else if (ffi::PyList_CheckExact(bins_obj) != 0 || ffi::PyTuple_CheckExact(bins_obj) != 0)
            && items(bins_obj).is_some_and(|v| v.len() == 2)
            && items(bins_obj).is_some_and(|v| {
                integer(v[0]).is_some()
                    || ffi::PyList_CheckExact(v[0]) != 0
                    || ffi::PyTuple_CheckExact(v[0]) != 0
                    || fields(t, v[0]).is_some()
            })
        {
            let elems = items(bins_obj)?;
            vec![
                parse_bin_arg(py, t, elems[0])?,
                parse_bin_arg(py, t, elems[1])?,
            ]
        } else {
            let b1 = parse_bin_arg(py, t, bins_obj)?;
            let b2 = parse_bin_arg(py, t, bins_obj)?;
            vec![b1, b2]
        };
        if bin_args
            .iter()
            .any(|b| matches!(b, BinArg::Edges(_, Some(_))))
        {
            return None; // explicit edge array may preserve its own dtype
        }
        let ranges = parse_dd_ranges(py, t, range_obj, 2)?;
        let density = flag(none_is_null(density_obj))?;
        let weights = if !none_is_null(weights_obj).is_null() {
            Some(vec_f64(py, t, weights_obj)?)
        } else {
            None
        };

        let (hist, mut edges) =
            run_histogramdd(py, t, vec![x, y], bin_args, ranges, density, weights)?;
        let h_obj = row(py, t, Kind::F64.type_num(), hist.shape(), hist.as_slice());
        let ey = edges.pop().unwrap();
        let ex = edges.pop().unwrap();
        Some(tuple(vec![h_obj, ex, ey]))
    }
}

/// `numpy.histogramdd(sample, bins=10, range=None, density=None, weights=None)`
pub unsafe fn histogramdd(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe {
        let names = [c"sample", c"bins", c"range", c"density", c"weights"];
        let [sample_obj, bins_obj, range_obj, density_obj, weights_obj] =
            arguments(names, 5, args, named)?;
        if t.native {
            let samples = if ffi::PyList_CheckExact(sample_obj) != 0
                || ffi::PyTuple_CheckExact(sample_obj) != 0
            {
                let elems = items(sample_obj)?;
                elems
                    .into_iter()
                    .map(|x| core_nd(py, x))
                    .collect::<Option<Vec<_>>>()?
            } else {
                let s = core_arr(py, sample_obj)?;
                if s.ndim() != 2 || s.shape()[0] == 0 || s.shape()[1] == 0 {
                    return None;
                }
                unstack(&s, 1).ok()?
            };
            let bins = core_dd_bins(py, bins_obj, samples.len())?;
            let (h, edges) =
                core_histogramdd(py, &samples, &bins, range_obj, density_obj, weights_obj)?;
            let made = (|| -> PyResult<*mut PyObject> {
                let h = to_python(py, h, None, false)?;
                let edges = edges
                    .into_iter()
                    .map(|e| to_python(py, e, None, false))
                    .collect::<PyResult<Vec<_>>>()?;
                let list = PyList::new(py, edges)?.into_any();
                Ok(PyTuple::new(py, [h, list])?.into_ptr())
            })();
            return Some(made.unwrap_or_else(|e| {
                e.restore(py);
                null_mut()
            }));
        }
        let sample_ops: Vec<Operand> = if let Some(s) = array(t, sample_obj) {
            if s.ndim != 2 || s.shape[0] == 0 || s.shape[1] == 0 {
                return None;
            }
            let (n, d) = (s.shape[0], s.shape[1]);
            let mut cols = Vec::with_capacity(d);
            for col in 0..d {
                let mut c = Operand::new(py, t, sample_obj)?;
                c.ndim = 1;
                c.shape[0] = n;
                c.strides[0] = s.strides[0];
                // Offset data pointer by `col * s.strides[1]` via slicing buffer copy if needed:
                let mut col_op = array(t, sample_obj)?;
                let mut col_buf = vec![0.0f64; n];
                let s0 = col_op.strides[0] / col_op.kind.size() as isize;
                let s1 = col_op.strides[1] / col_op.kind.size() as isize;
                with_type!(col_op.kind, T => {
                    let p = col_op.data().cast::<T>();
                    for (i, dst) in col_buf.iter_mut().enumerate() {
                        *dst = Cast::<f64>::cast(*p.offset(i as isize * s0 + col as isize * s1));
                    }
                });
                let _ = &mut c;
                let _ = &mut col_op;
                cols.push(col_buf);
            }
            // Build temporary arrays via run_histogramdd_f64? Simpler: store in Vec<Array<f64>>.
            let density = flag(none_is_null(density_obj))?;
            let weights = if !none_is_null(weights_obj).is_null() {
                Some(vec_f64(py, t, weights_obj)?)
            } else {
                None
            };
            let bin_args = parse_dd_bins(py, t, bins_obj, d)?;
            if bin_args
                .iter()
                .any(|b| matches!(b, BinArg::Edges(_, Some(_))))
            {
                return None;
            }
            let ranges = parse_dd_ranges(py, t, range_obj, d)?;
            let col_arrays: Vec<Array<f64>> = cols
                .into_iter()
                .map(|c| Array::from_vec(c, &[n]).ok())
                .collect::<Option<Vec<_>>>()?;
            let views: Vec<View<'_, f64>> = col_arrays.iter().map(|a| a.view()).collect();
            let mut edge_bufs: Vec<Vec<f64>> = vec![Vec::new(); d];
            let hb: Vec<HistBins<'_, f64>> = bin_args
                .iter()
                .zip(edge_bufs.iter_mut())
                .map(|(b, buf)| match b {
                    BinArg::Count(_) | BinArg::Edges(_, _) => b.as_hist_bins::<f64>(buf),
                    _ => HistBins::Count(0),
                })
                .collect();
            let (hist, edges_f64) =
                numers::histogramdd(&views, &hb, ranges.as_deref(), density, weights.as_deref())
                    .ok()?;
            if density
                && hist
                    .as_slice()
                    .iter()
                    .any(|x| x.is_nan() || x.is_infinite())
            {
                return None;
            }
            let edge_kind = if s.kind == Kind::F32 {
                Kind::F32
            } else {
                Kind::F64
            };
            let h_obj = row(py, t, Kind::F64.type_num(), hist.shape(), hist.as_slice());
            let mut py_edges = Vec::with_capacity(d);
            for ef in &edges_f64 {
                let e_obj = if edge_kind == Kind::F32 {
                    let v32: Vec<f32> = ef.as_slice().iter().map(|&x| x as f32).collect();
                    row(py, t, Kind::F32.type_num(), ef.shape(), &v32)
                } else {
                    row(py, t, Kind::F64.type_num(), ef.shape(), ef.as_slice())
                };
                if e_obj.is_null() {
                    ffi::Py_DECREF(h_obj);
                    for p in py_edges {
                        ffi::Py_DECREF(p);
                    }
                    return Some(null_mut());
                }
                py_edges.push(e_obj);
            }
            let list_bound = PyList::new(
                py,
                py_edges.into_iter().map(|p| Bound::from_owned_ptr(py, p)),
            )
            .ok()?;
            return Some(tuple(vec![h_obj, list_bound.into_ptr()]));
        } else if ffi::PyList_CheckExact(sample_obj) != 0
            || ffi::PyTuple_CheckExact(sample_obj) != 0
        {
            let elems = items(sample_obj)?;
            elems
                .into_iter()
                .map(|x| array(t, x))
                .collect::<Option<Vec<_>>>()?
        } else {
            return None;
        };

        let d = sample_ops.len();
        let bin_args = parse_dd_bins(py, t, bins_obj, d)?;
        if bin_args
            .iter()
            .any(|b| matches!(b, BinArg::Edges(_, Some(_))))
        {
            return None;
        }
        let ranges = parse_dd_ranges(py, t, range_obj, d)?;
        let density = flag(none_is_null(density_obj))?;
        let weights = if !none_is_null(weights_obj).is_null() {
            Some(vec_f64(py, t, weights_obj)?)
        } else {
            None
        };
        let (hist, py_edges) =
            run_histogramdd(py, t, sample_ops, bin_args, ranges, density, weights)?;
        let h_obj = row(py, t, Kind::F64.type_num(), hist.shape(), hist.as_slice());
        let list_bound = PyList::new(
            py,
            py_edges.into_iter().map(|p| Bound::from_owned_ptr(py, p)),
        )
        .ok()?;
        Some(tuple(vec![h_obj, list_bound.into_ptr()]))
    }
}

/// `bins=` of `numpy.histogramdd` for `d` axes, for the core.
unsafe fn core_dd_bins(py: Python<'_>, obj: *mut PyObject, d: usize) -> Option<Vec<CoreBins>> {
    unsafe {
        if obj.is_null() {
            return Some(vec![CoreBins::Rule(HistBins::Count(10)); d]);
        }
        if let Some(k) = integer(obj) {
            return (k >= 1).then(|| vec![CoreBins::Rule(HistBins::Count(k as usize)); d]);
        }
        if ffi::PyList_CheckExact(obj) == 0 && ffi::PyTuple_CheckExact(obj) == 0 {
            return None;
        }
        let elems = items(obj)?;
        if elems.len() != d {
            return None;
        }
        elems.into_iter().map(|el| core_bins(py, el)).collect()
    }
}

unsafe fn parse_dd_bins(
    py: Python<'_>,
    t: &Types,
    bins_obj: *mut PyObject,
    d: usize,
) -> Option<Vec<BinArg>> {
    unsafe {
        if bins_obj.is_null() {
            return Some((0..d).map(|_| BinArg::Count(10)).collect());
        }
        if let Some(k) = integer(bins_obj) {
            return (k >= 1).then(|| (0..d).map(|_| BinArg::Count(k as usize)).collect());
        }
        if ffi::PyList_CheckExact(bins_obj) != 0 || ffi::PyTuple_CheckExact(bins_obj) != 0 {
            let elems = items(bins_obj)?;
            if elems.len() == d {
                return elems
                    .into_iter()
                    .map(|el| parse_bin_arg(py, t, el))
                    .collect();
            }
        }
        None
    }
}

// ---------------------------------------------------------------------------
// 14. lexsort
// ---------------------------------------------------------------------------

/// `numpy.lexsort(keys, axis=-1)`
#[allow(clippy::useless_conversion)]
pub unsafe fn lexsort(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let [keys_obj, axis_obj] = arguments([c"keys", c"axis"], 2, args, named)?;
        if t.native {
            let keys = if ffi::PyList_CheckExact(keys_obj) != 0
                || ffi::PyTuple_CheckExact(keys_obj) != 0
            {
                let elems = items(keys_obj)?;
                elems
                    .into_iter()
                    .map(|x| core_nd(py, x))
                    .collect::<Option<Vec<_>>>()?
            } else {
                let k = core_arr(py, keys_obj)?;
                if k.ndim() <= 1 || k.shape()[0] == 0 {
                    return None;
                }
                unstack(&k, 0).ok()?
            };
            let first = keys.first()?;
            let axis = core_axis(axis_obj, first.ndim())?;
            let result = core_run(py, first.len() * keys.len(), || {
                extra_dyn::lexsort(&keys, axis)
            });
            return core_result(py, result, false);
        }
        let mut rank_vecs: Vec<Vec<u64>> = Vec::new();
        let shape: Vec<usize>;
        let axis: usize;

        if let Some(k_arr) = array(t, keys_obj) {
            if k_arr.ndim <= 1 || k_arr.shape[0] == 0 {
                return None;
            }
            let num_keys = k_arr.shape[0];
            shape = k_arr.shape()[1..].to_vec();
            axis = if axis_obj.is_null() {
                position(-1, shape.len())?
            } else {
                position(integer(axis_obj)?, shape.len())?
            };
            let per_key: usize = shape.iter().product();
            let ks = k_arr.elements(k_arr.shape());
            let sub_strides = &ks[1..k_arr.ndim];
            let s0 = ks[0];
            let out_s = c_strides(&shape);
            rank_vecs.reserve(num_keys);
            for ki in 0..num_keys {
                let mut buf = vec![0u64; per_key];
                if per_key > 0 {
                    with_type!(k_arr.kind, T => {
                        let base = k_arr.data().cast::<T>().offset(ki as isize * s0);
                        raw::unary::<T, u64>(
                            &shape,
                            (base, sub_strides),
                            (buf.as_mut_ptr(), &out_s[..shape.len()]),
                            |x| x.rank().into(),
                        );
                    });
                }
                rank_vecs.push(buf);
            }
        } else if ffi::PyList_CheckExact(keys_obj) != 0 || ffi::PyTuple_CheckExact(keys_obj) != 0 {
            let elems = items(keys_obj)?;
            if elems.is_empty() {
                return None;
            }
            let ops: Vec<Operand> = elems
                .into_iter()
                .map(|x| array(t, x))
                .collect::<Option<Vec<_>>>()?;
            if ops[0].ndim == 0 {
                return None;
            }
            shape = ops[0].shape().to_vec();
            for op in &ops[1..] {
                if op.shape() != shape.as_slice() {
                    return None;
                }
            }
            axis = if axis_obj.is_null() {
                position(-1, shape.len())?
            } else {
                position(integer(axis_obj)?, shape.len())?
            };
            let per_key: usize = shape.iter().product();
            let out_s = c_strides(&shape);
            rank_vecs.reserve(ops.len());
            for op in &ops {
                let mut buf = vec![0u64; per_key];
                if per_key > 0 {
                    let s = op.elements(&shape);
                    with_type!(op.kind, T => {
                        raw::unary::<T, u64>(
                            &shape,
                            (op.data().cast(), &s[..shape.len()]),
                            (buf.as_mut_ptr(), &out_s[..shape.len()]),
                            |x| x.rank().into(),
                        );
                    });
                }
                rank_vecs.push(buf);
            }
        } else {
            return None;
        }

        let new = new_array(py, t, Kind::POSITION.type_num(), &shape, 0);
        if new.is_null() {
            return Some(new);
        }
        let c_s = c_strides(&shape);
        let ptrs: Vec<(*const u64, &[isize])> = rank_vecs
            .iter()
            .map(|v| (v.as_ptr(), &c_s[..shape.len()]))
            .collect();
        let (out, so) = target::<usize>(new);
        let work: usize = shape.iter().product();
        watched(py, Kind::Bool, work * rank_vecs.len(), || {
            raw::lexsort_rows(&shape, axis, &ptrs, (out, &so[..shape.len()]));
        });
        Some(new)
    }
}

// ---------------------------------------------------------------------------
// 15. isin & 16..19. set ops
// ---------------------------------------------------------------------------

/// `numpy.isin(element, test_elements, assume_unique=False, invert=False, *, kind=None)`
pub unsafe fn isin(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let names = [
            c"element",
            c"test_elements",
            c"assume_unique",
            c"invert",
            c"kind",
        ];
        let [el_obj, test_obj, assume_obj, invert_obj, kind_obj] =
            arguments(names, 4, args, named)?;
        let assume_unique = flag(none_is_null(assume_obj))?;
        let invert = flag(none_is_null(invert_obj))?;
        let kind_obj = none_is_null(kind_obj);
        let kind_is_table = !kind_obj.is_null() && is_text(kind_obj, &[c"table"]);
        if !kind_obj.is_null() && !kind_is_table && !is_text(kind_obj, &[c"sort"]) {
            return None;
        }
        if t.native {
            let (el, test) = (Nums::default().value(py, el_obj)?, core_nd(py, test_obj)?);
            let len = match &el {
                CoreValue::Array(a) => a.len(),
                _ => 1,
            } + test.len();
            let result = core_run(py, len, || {
                extra_dyn::isin(el.arg(), &test, assume_unique, invert, kind_is_table)
            });
            return core_result(py, result, false);
        }
        let el0 = Operand::new(py, t, el_obj)?;
        let test0 = array(t, test_obj)?;
        let (cmp_kind, _) = common(Op::Equal, &[el0, test0])?;
        if kind_is_table && cmp_kind.is_float() {
            return None; // NumPy raises ValueError for kind='table' on floats
        }
        let mut el = Operand::new(py, t, el_obj)?;
        let mut test = array(t, test_obj)?;
        el.settle(cmp_kind)?;
        el.convert(cmp_kind);
        test.convert(cmp_kind);
        test.flatten();

        let shape = el.shape().to_vec();
        let new = new_out_array(py, t, Kind::Bool.type_num(), &shape, 0);
        if new.is_null() {
            return Some(new);
        }
        let se = el.elements(&shape);
        let (out, so) = target::<RawBool>(new);
        let nt = test.shape[0];
        watched(py, Kind::Bool, shape.iter().product::<usize>() + nt, || {
            with_type!(cmp_kind, T => {
                let ts = if nt == 0 {
                    &[][..]
                } else {
                    std::slice::from_raw_parts(test.data().cast::<T>(), nt)
                };
                raw::isin_raw::<T>(
                    &shape,
                    (el.data().cast(), &se[..shape.len()]),
                    ts,
                    assume_unique,
                    invert,
                    (out, &so[..shape.len()]),
                );
            });
        });
        Some(new)
    }
}

/// `numpy.intersect1d(ar1, ar2, assume_unique=False, return_indices=False)`
pub unsafe fn intersect1d(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe {
        let names = [c"ar1", c"ar2", c"assume_unique", c"return_indices"];
        let [a1_obj, a2_obj, assume_obj, ret_idx_obj] = arguments(names, 4, args, named)?;
        let assume_unique = flag(none_is_null(assume_obj))?;
        let return_indices = flag(none_is_null(ret_idx_obj))?;
        if t.native {
            let mut nums = Nums::default();
            let (a1, a2) = (nums.nd(py, a1_obj)?, nums.nd(py, a2_obj)?);
            let result = core_run(py, a1.len() + a2.len(), || {
                extra_dyn::intersect1d(&a1, &a2, assume_unique, return_indices)
            });
            let mut parts = result.ok()?.into_iter();
            let mut out = vec![nums.result(py, Ok(parts.next()?), false)?];
            for p in parts {
                out.push(core_result(py, Ok(p), false)?);
            }
            if out.iter().any(|p| p.is_null()) {
                for p in out {
                    ffi::Py_XDECREF(p);
                }
                return Some(null_mut());
            }
            return Some(if return_indices {
                tuple(out)
            } else {
                out.pop()?
            });
        }
        let a1_0 = array(t, a1_obj)?;
        let a2_0 = array(t, a2_obj)?;
        let (kind, type_num) = common(Op::Add, &[a1_0, a2_0])?;
        let mut a1 = array(t, a1_obj)?;
        let mut a2 = array(t, a2_obj)?;
        if any_nan(&a1) || any_nan(&a2) {
            return None; // IEEE-754 NaN != NaN
        }
        a1.convert(kind);
        a2.convert(kind);
        a1.flatten();
        a2.flatten();
        let (n1, n2) = (a1.shape[0], a2.shape[0]);

        with_type!(kind, T => {
            let s1 = if n1 == 0 { &[][..] } else { std::slice::from_raw_parts(a1.data().cast::<T>(), n1) };
            let s2 = if n2 == 0 { &[][..] } else { std::slice::from_raw_parts(a2.data().cast::<T>(), n2) };
            let mut res = (Vec::new(), Vec::new(), Vec::new());
            watched(py, Kind::Bool, n1 + n2, || {
                res = raw::intersect1d_raw(s1, s2, assume_unique, return_indices);
            });
            let (vals, i1, i2) = res;
            let v_obj = row(py, t, type_num, &[vals.len()], &vals);
            if !return_indices {
                return Some(v_obj);
            }
            let i1_obj = row(py, t, Kind::POSITION.type_num(), &[i1.len()], &i1);
            let i2_obj = row(py, t, Kind::POSITION.type_num(), &[i2.len()], &i2);
            Some(tuple(vec![v_obj, i1_obj, i2_obj]))
        })
    }
}

/// `numpy.union1d(ar1, ar2)`
pub unsafe fn union1d(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let [a1_obj, a2_obj] = arguments([c"ar1", c"ar2"], 2, args, named)?;
        if t.native {
            let mut nums = Nums::default();
            let (a1, a2) = (nums.nd(py, a1_obj)?, nums.nd(py, a2_obj)?);
            let result = core_run(py, a1.len() + a2.len(), || extra_dyn::union1d(&a1, &a2));
            return nums.result(py, result, false);
        }
        let a1_0 = array(t, a1_obj)?;
        let a2_0 = array(t, a2_obj)?;
        let (kind, type_num) = common(Op::Add, &[a1_0, a2_0])?;
        let mut a1 = array(t, a1_obj)?;
        let mut a2 = array(t, a2_obj)?;
        a1.convert(kind);
        a2.convert(kind);
        a1.flatten();
        a2.flatten();
        let (n1, n2) = (a1.shape[0], a2.shape[0]);
        with_type!(kind, T => {
            let s1 = if n1 == 0 { &[][..] } else { std::slice::from_raw_parts(a1.data().cast::<T>(), n1) };
            let s2 = if n2 == 0 { &[][..] } else { std::slice::from_raw_parts(a2.data().cast::<T>(), n2) };
            let mut vals = Vec::new();
            watched(py, Kind::Bool, n1 + n2, || {
                vals = raw::union1d_raw(s1, s2);
            });
            Some(row(py, t, type_num, &[vals.len()], &vals))
        })
    }
}

/// `numpy.setdiff1d(ar1, ar2, assume_unique=False)`
pub unsafe fn setdiff1d(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe {
        let [a1_obj, a2_obj, assume_obj] =
            arguments([c"ar1", c"ar2", c"assume_unique"], 3, args, named)?;
        let assume_unique = flag(none_is_null(assume_obj))?;
        if t.native {
            let mut nums = Nums::default();
            let (a1, a2) = (nums.nd(py, a1_obj)?, nums.nd(py, a2_obj)?);
            let result = core_run(py, a1.len() + a2.len(), || {
                extra_dyn::setdiff1d(&a1, &a2, assume_unique)
            });
            return nums.result(py, result, false);
        }
        let a1_0 = array(t, a1_obj)?;
        let a2_0 = array(t, a2_obj)?;
        let (cmp_kind, _) = common(Op::Equal, &[a1_0, a2_0])?;

        let mut a1 = array(t, a1_obj)?;
        let mut a2 = array(t, a2_obj)?;
        if any_nan(&a1) || any_nan(&a2) {
            return None;
        }
        let out_kind = a1.kind;
        let out_type = a1.type_num;

        if out_kind == cmp_kind {
            a1.flatten();
            a2.convert(cmp_kind);
            a2.flatten();
            let (n1, n2) = (a1.shape[0], a2.shape[0]);
            return with_type!(out_kind, T => {
                let s1 = if n1 == 0 { &[][..] } else { std::slice::from_raw_parts(a1.data().cast::<T>(), n1) };
                let s2 = if n2 == 0 { &[][..] } else { std::slice::from_raw_parts(a2.data().cast::<T>(), n2) };
                let mut vals = Vec::new();
                watched(py, Kind::Bool, n1 + n2, || {
                    vals = raw::setdiff1d_raw(s1, s2, assume_unique);
                });
                Some(row(py, t, out_type, &[vals.len()], &vals))
            });
        }

        // Mixed kinds: deduplicate `a1` in `out_kind` if needed, check membership in `cmp_kind`.
        a1.flatten();
        let n1 = a1.shape[0];
        let mut a1_ranks: Vec<u64> = Vec::new();
        let mut a1_uniq_indices: Vec<usize> = Vec::new();
        if !assume_unique {
            with_type!(out_kind, T => {
                let s1 = if n1 == 0 { &[][..] } else { std::slice::from_raw_parts(a1.data().cast::<T>(), n1) };
                let (_, idx, _, _) = raw::distinct_all(s1);
                a1_uniq_indices = idx;
                let _ = &mut a1_ranks;
            });
        }

        let mut a1_cmp = array(t, a1_obj)?;
        a1_cmp.convert(cmp_kind);
        a1_cmp.flatten();
        a2.convert(cmp_kind);
        a2.flatten();
        let n2 = a2.shape[0];
        let mut keep_indices: Vec<usize> = Vec::new();
        with_type!(cmp_kind, C => {
            let s1c = if n1 == 0 { &[][..] } else { std::slice::from_raw_parts(a1_cmp.data().cast::<C>(), n1) };
            let s2c = if n2 == 0 { &[][..] } else { std::slice::from_raw_parts(a2.data().cast::<C>(), n2) };
            let mut b_keys: Vec<<C as Reduce>::Mask> = s2c.iter().map(|x| x.rank()).collect();
            b_keys.sort_unstable();
            b_keys.dedup();
            if assume_unique {
                for (i, x) in s1c.iter().enumerate() {
                    if b_keys.binary_search(&x.rank()).is_err() {
                        keep_indices.push(i);
                    }
                }
            } else {
                for &i in &a1_uniq_indices {
                    if b_keys.binary_search(&s1c[i].rank()).is_err() {
                        keep_indices.push(i);
                    }
                }
            }
        });

        with_type!(out_kind, T => {
            let s1 = if n1 == 0 { &[][..] } else { std::slice::from_raw_parts(a1.data().cast::<T>(), n1) };
            let vals: Vec<T> = keep_indices.iter().map(|&i| s1[i]).collect();
            Some(row(py, t, out_type, &[vals.len()], &vals))
        })
    }
}

/// `numpy.setxor1d(ar1, ar2, assume_unique=False)`
pub unsafe fn setxor1d(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let [a1_obj, a2_obj, assume_obj] =
            arguments([c"ar1", c"ar2", c"assume_unique"], 3, args, named)?;
        let assume_unique = flag(none_is_null(assume_obj))?;
        if t.native {
            let mut nums = Nums::default();
            let (a1, a2) = (nums.nd(py, a1_obj)?, nums.nd(py, a2_obj)?);
            let result = core_run(py, a1.len() + a2.len(), || {
                extra_dyn::setxor1d(&a1, &a2, assume_unique)
            });
            return nums.result(py, result, false);
        }
        let a1_0 = array(t, a1_obj)?;
        let a2_0 = array(t, a2_obj)?;
        let (kind, type_num) = common(Op::Add, &[a1_0, a2_0])?;
        let mut a1 = array(t, a1_obj)?;
        let mut a2 = array(t, a2_obj)?;
        if any_nan(&a1) || any_nan(&a2) {
            return None; // IEEE-754 NaN != NaN
        }
        a1.convert(kind);
        a2.convert(kind);
        a1.flatten();
        a2.flatten();
        let (n1, n2) = (a1.shape[0], a2.shape[0]);
        with_type!(kind, T => {
            let s1 = if n1 == 0 { &[][..] } else { std::slice::from_raw_parts(a1.data().cast::<T>(), n1) };
            let s2 = if n2 == 0 { &[][..] } else { std::slice::from_raw_parts(a2.data().cast::<T>(), n2) };
            let mut vals = Vec::new();
            watched(py, Kind::Bool, n1 + n2, || {
                vals = raw::setxor1d_raw(s1, s2, assume_unique);
            });
            Some(row(py, t, type_num, &[vals.len()], &vals))
        })
    }
}

// ---------------------------------------------------------------------------
// 20..23. unique_all, unique_counts, unique_inverse, unique_values
// ---------------------------------------------------------------------------

unsafe fn unique_kind(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
    want_index: bool,
    want_inverse: bool,
    want_counts: bool,
) -> Option<(*mut PyObject, *mut PyObject, *mut PyObject, *mut PyObject)> {
    unsafe {
        let [x_obj] = arguments([c"x"], 1, args, named)?;
        if t.native {
            let mut nums = Nums::default();
            let x = nums.array(py, x_obj)?;
            let u = core_run(py, x.len(), || {
                extra_dyn::unique(&x, want_index, want_inverse, want_counts)
            })
            .ok()?;
            let out = |a: Option<DynArray>| match a.map(|a| to_python(py, a, None, false)) {
                None => null_mut(),
                Some(Ok(a)) => a.into_ptr(),
                Some(Err(e)) => {
                    e.restore(py);
                    null_mut()
                }
            };
            let values = nums.result(py, Ok(u.values), false)?;
            return Some((values, out(u.indices), out(u.inverse), out(u.counts)));
        }
        fields(t, x_obj)?;
        let mut a = Operand::new(py, t, x_obj)?;
        if any_nan(&a) {
            return None; // Array API unique_* use equal_nan=False
        }
        let (ndim, shape) = (a.ndim, a.shape);
        a.flatten();
        let n = a.shape[0];
        with_type!(a.kind, T => {
            let data: &[T] = match n {
                0 => &[],
                _ => std::slice::from_raw_parts(a.data().cast(), n),
            };
            let mut found = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            watched(py, Kind::Bool, n, || {
                if !want_index && !want_inverse && !want_counts {
                    let ranks = data.iter().map(|x| x.rank()).collect();
                    found.0 = raw::distinct::<T>(ranks);
                } else if !want_index && !want_inverse && want_counts {
                    let ranks = data.iter().map(|x| x.rank()).collect();
                    let (v, c) = raw::distinct_counts::<T>(ranks);
                    found.0 = v;
                    found.3 = c;
                } else {
                    found = raw::distinct_all(data);
                }
            });
            let (values, indices, inverse, counts) = found;
            let v_obj = row(py, t, a.type_num, &[values.len()], &values);
            if v_obj.is_null() {
                return None;
            }
            let i_obj = if want_index {
                row(py, t, Kind::POSITION.type_num(), &[indices.len()], &indices)
            } else {
                null_mut()
            };
            let inv_obj = if want_inverse {
                let inv_shape = &shape[..ndim];
                let inv_new = new_out_array(py, t, Kind::POSITION.type_num(), inv_shape, 0);
                if !inv_new.is_null() {
                    target::<usize>(inv_new)
                        .0
                        .copy_from_nonoverlapping(inverse.as_ptr(), inverse.len());
                }
                inv_new
            } else {
                null_mut()
            };
            let c_obj = if want_counts {
                row(py, t, Kind::POSITION.type_num(), &[counts.len()], &counts)
            } else {
                null_mut()
            };
            Some((v_obj, i_obj, inv_obj, c_obj))
        })
    }
}

/// `numpy.unique_all(x)`
pub unsafe fn unique_all(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    let (v, i, inv, c) = unsafe { unique_kind(py, t, args, named, true, true, true)? };
    if i.is_null() || inv.is_null() || c.is_null() {
        unsafe {
            ffi::Py_XDECREF(v);
            ffi::Py_XDECREF(i);
            ffi::Py_XDECREF(inv);
            ffi::Py_XDECREF(c);
        }
        return Some(null_mut());
    }
    Some(unsafe {
        named_tuple(
            py,
            "numpy.lib._arraysetops_impl",
            "UniqueAllResult",
            &[v, i, inv, c],
        )
    })
}

/// `numpy.unique_counts(x)`
pub unsafe fn unique_counts(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    let (v, _, _, c) = unsafe { unique_kind(py, t, args, named, false, false, true)? };
    if c.is_null() {
        unsafe { ffi::Py_XDECREF(v) };
        return Some(null_mut());
    }
    Some(unsafe {
        named_tuple(
            py,
            "numpy.lib._arraysetops_impl",
            "UniqueCountsResult",
            &[v, c],
        )
    })
}

/// `numpy.unique_inverse(x)`
pub unsafe fn unique_inverse(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    let (v, _, inv, _) = unsafe { unique_kind(py, t, args, named, false, true, false)? };
    if inv.is_null() {
        unsafe { ffi::Py_XDECREF(v) };
        return Some(null_mut());
    }
    Some(unsafe {
        named_tuple(
            py,
            "numpy.lib._arraysetops_impl",
            "UniqueInverseResult",
            &[v, inv],
        )
    })
}

/// `numpy.unique_values(x)`
pub unsafe fn unique_values(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    let (v, _, _, _) = unsafe { unique_kind(py, t, args, named, false, false, false)? };
    Some(v)
}
