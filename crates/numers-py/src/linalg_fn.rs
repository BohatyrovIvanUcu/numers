//! Wave 2 linear algebra and tensor contraction Python bindings.
//!
//! Top-level `numpy` functions (`kron`, `tensordot`, `vecdot`, `matvec`, `vecmat`, `einsum`,
//! `einsum_path`) and `numpy.linalg` functions (`cond`, `cross`, `diagonal`, `eig`, `eigvals`,
//! `matmul`, `matrix_norm`, `matrix_power`, `matrix_transpose`, `multi_dot`, `outer`, `tensordot`,
//! `tensorinv`, `tensorsolve`, `trace`, `vecdot`, `vector_norm`).

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::{CStr, c_int};
use std::mem::size_of;
use std::ptr::null_mut;

use numers::raw::{RawBool, axis_order, broadcast_shape, cross_raw};
use numers::{
    Array, EinsumOptimize, EinsumSpec, Element, MAX_NDIM, MatrixNormOrd, View, parse_subscripts,
};
use numpy::npyffi::{
    NPY_ARRAY_C_CONTIGUOUS, NPY_ARRAY_WRITEABLE, NPY_TYPES, PY_ARRAY_API, npy_intp,
};
use pyo3::ffi::{self, PyObject};
use pyo3::prelude::*;
use pyo3::types::{PyList, PyString, PyTuple};

use crate::array::{Types, fields};
use crate::create_fn::parse_dtype;
use crate::decompose::tuple as linalg_tuple;
use crate::function::{Named, arguments};
use crate::linalg::{
    Product, check_out_core, common_num, dyn_to_py, finish_out_core, outer as linalg_outer_impl,
    outer_by_core, output_num, product, product_by_core, watched, watched_core,
};
use crate::manip_fn::{Casting, can_cast, diagonal_impl, parse_casting, trace_impl};
use crate::operand::{Kind, Operand, with_type};
use crate::reduce::{flag, integer};
use crate::shape_fn::matrix_transpose as top_matrix_transpose;
use crate::sort::{array, integers, is_text, items, none_is_null, position, target};
use crate::ufunc::{Op, WARN_ON_WRITE, common, new_array, new_scalar};

type Output = Option<*mut PyObject>;

/// Validates `positional` positional-only args and `names` keyword-only args.
unsafe fn kw_only<const N: usize>(
    positional: usize,
    names: [&CStr; N],
    args: &[*mut PyObject],
    named: &Named,
) -> Option<[*mut PyObject; N]> {
    if args.len() != positional {
        return None;
    }
    let mut values: [*mut PyObject; N] = [null_mut(); N];
    for &(name, value) in named {
        let is =
            |n: &&CStr| unsafe { ffi::PyUnicode_CompareWithASCIIString(name, n.as_ptr()) == 0 };
        let slot = &mut values[names.iter().position(is)?];
        if !slot.is_null() {
            return None;
        }
        *slot = value;
    }
    Some(values)
}

/// Converts an `Operand` (already converted to `T`'s kind) into a `numers::View<'_, T>`.
unsafe fn view_of<T>(op: &Operand) -> Option<View<'_, T>> {
    let size = size_of::<T>() as isize;
    let mut elem_strides = [0isize; MAX_NDIM];
    for i in 0..op.ndim {
        elem_strides[i] = op.strides[i] / size;
    }
    unsafe { View::from_raw_parts(op.data().cast(), op.shape(), &elem_strides[..op.ndim]).ok() }
}

/// Creates a Python `Array` (or 0-D `ndarray` / NumPy scalar) from a `numers::Array<T>`.
/// Takes the GIL back first: it is called inside `watched`, which lets it go for large work.
unsafe fn to_py<T: Copy>(
    py: Python<'_>,
    t: &Types,
    type_num: c_int,
    arr: Array<T>,
    scalar_if_0d: bool,
    order: c_int,
) -> Output {
    unsafe {
        let gil = ffi::PyGILState_Ensure();
        let out = to_py_held(py, t, type_num, arr, scalar_if_0d, order);
        ffi::PyGILState_Release(gil);
        out
    }
}

unsafe fn to_py_held<T: Copy>(
    py: Python<'_>,
    t: &Types,
    type_num: c_int,
    arr: Array<T>,
    scalar_if_0d: bool,
    order: c_int,
) -> Output {
    unsafe {
        let shape = arr.shape();
        if shape.is_empty() {
            let mut val = arr.into_vec()[0];
            if scalar_if_0d {
                return Some(new_scalar(py, type_num, (&raw mut val).cast()));
            }
            let descr = PY_ARRAY_API.PyArray_DescrFromType(py, type_num);
            if descr.is_null() {
                return Some(null_mut());
            }
            let obj = PY_ARRAY_API.PyArray_NewFromDescr(
                py,
                t.ndarray,
                descr,
                0,
                null_mut(),
                null_mut(),
                null_mut(),
                0,
                null_mut(),
            );
            if obj.is_null() {
                return Some(null_mut());
            }
            let dst = crate::array::of(obj).data.cast::<T>();
            dst.write(val);
            return Some(obj);
        }

        let new = new_array(py, t, type_num, shape, order);
        if new.is_null() {
            return Some(new);
        }
        if order == 0 {
            let dst = target::<T>(new).0;
            std::ptr::copy_nonoverlapping(arr.as_slice().as_ptr(), dst, arr.as_slice().len());
        } else {
            // Fortran-order output: copy via strided C view.
            let c_arr = new_array(py, t, type_num, shape, 0);
            if c_arr.is_null() {
                ffi::Py_DECREF(new);
                return Some(c_arr);
            }
            let dst = target::<T>(c_arr).0;
            std::ptr::copy_nonoverlapping(arr.as_slice().as_ptr(), dst, arr.as_slice().len());
            let ok = crate::native::copy_into(py, new, c_arr) == 0;
            ffi::Py_DECREF(c_arr);
            if !ok {
                ffi::Py_DECREF(new);
                return Some(null_mut());
            }
        }
        Some(new)
    }
}

/// Copies a newly created array `new` into an existing `out` array if compatible.
unsafe fn copy_into_out(
    py: Python<'_>,
    t: &Types,
    out: *mut PyObject,
    new: *mut PyObject,
) -> Output {
    const READY: c_int = NPY_ARRAY_WRITEABLE | NPY_ARRAY_C_CONTIGUOUS;
    unsafe {
        if new.is_null() {
            return Some(null_mut());
        }
        let Some(f) = fields(t, out) else {
            ffi::Py_DECREF(new);
            return None;
        };
        let Some(target_op) = Operand::from_array(f) else {
            ffi::Py_DECREF(new);
            return None;
        };
        if f.flags & (READY | WARN_ON_WRITE) != READY {
            ffi::Py_DECREF(new);
            return None;
        }
        let Some(made_f) = fields(t, new) else {
            ffi::Py_DECREF(new);
            return None;
        };
        let Some(made_op) = Operand::from_array(made_f) else {
            ffi::Py_DECREF(new);
            return None;
        };
        let fits = made_op.type_num == target_op.type_num && made_op.shape() == target_op.shape();
        let copied = fits && crate::native::copy_into(py, out, new) == 0;
        ffi::Py_DECREF(new);
        match (fits, copied) {
            (false, _) => None,
            (_, true) => Some(ffi::Py_NewRef(out)),
            (_, false) => Some(null_mut()),
        }
    }
}

/// Checks `out` is a writable C-contiguous array compatible before doing heavy work.
unsafe fn check_out_target(t: &Types, out: *mut PyObject) -> Option<Operand> {
    const READY: c_int = NPY_ARRAY_WRITEABLE | NPY_ARRAY_C_CONTIGUOUS;
    unsafe {
        let f = fields(t, out)?;
        let op = Operand::from_array(f)?;
        if f.flags & (READY | WARN_ON_WRITE) != READY {
            return None;
        }
        Some(op)
    }
}

/// Output float kind for linalg routines: `F32` if all inputs are `F32`, else `F64`.
fn float_kind(ops: &[&Operand]) -> Kind {
    if ops.iter().all(|x| x.kind == Kind::F32) {
        Kind::F32
    } else {
        Kind::F64
    }
}

/// Loads finite float64 `Array` from an `Operand` (allowing 0-sized shapes).
unsafe fn load_f64(op: &mut Operand, min_ndim: usize) -> Option<Array<f64>> {
    if op.ndim < min_ndim {
        return None;
    }
    let shape = op.shape().to_vec();
    unsafe {
        op.convert(Kind::F64);
        op.flatten();
        let n = op.shape[0];
        let data = if n == 0 {
            Vec::new()
        } else {
            let slice = std::slice::from_raw_parts(op.data().cast::<f64>(), n);
            if !slice.iter().all(|x| x.is_finite()) {
                return None;
            }
            slice.to_vec()
        };
        Array::from_vec(data, &shape).ok()
    }
}

fn fits_float(kind: Kind, data: &[f64], allow_inf: bool) -> bool {
    data.iter().all(|&x| {
        if x.is_nan() {
            return false;
        }
        if !allow_inf && !x.is_finite() {
            return false;
        }
        kind == Kind::F64 || !x.is_finite() || (x as f32).is_finite()
    })
}

/// Converts a `numers::Array<f64>` into an `F32` or `F64` Python array / scalar.
unsafe fn give_f64(
    py: Python<'_>,
    t: &Types,
    kind: Kind,
    x: Array<f64>,
    scalar_if_0d: bool,
    allow_inf: bool,
) -> Output {
    if !fits_float(kind, x.as_slice(), allow_inf) {
        return None;
    }
    unsafe {
        if x.shape().is_empty() && scalar_if_0d {
            let v = x.into_vec()[0];
            return Some(match kind {
                Kind::F32 => {
                    let mut v32 = v as f32;
                    new_scalar(py, kind.type_num(), (&raw mut v32).cast())
                }
                _ => {
                    let mut v64 = v;
                    new_scalar(py, kind.type_num(), (&raw mut v64).cast())
                }
            });
        }
        if kind == Kind::F32 {
            let shape = x.shape().to_vec();
            let f32_vec: Vec<f32> = x.into_vec().into_iter().map(|v| v as f32).collect();
            let arr32 = Array::from_vec(f32_vec, &shape).ok()?;
            to_py(py, t, kind.type_num(), arr32, scalar_if_0d, 0)
        } else {
            to_py(py, t, kind.type_num(), x, scalar_if_0d, 0)
        }
    }
}

/// Converts complex `(re, im)` arrays into `NPY_CFLOAT` or `NPY_CDOUBLE` Python array.
unsafe fn give_complex(
    py: Python<'_>,
    t: &Types,
    kind: Kind,
    re: Array<f64>,
    im: Array<f64>,
) -> Output {
    if !fits_float(kind, re.as_slice(), false) || !fits_float(kind, im.as_slice(), false) {
        return None;
    }
    let ctype = if kind == Kind::F32 {
        NPY_TYPES::NPY_CFLOAT as c_int
    } else {
        NPY_TYPES::NPY_CDOUBLE as c_int
    };
    unsafe {
        let new = new_array(py, t, ctype, re.shape(), 0);
        if new.is_null() {
            return Some(new);
        }
        let n = re.as_slice().len();
        if kind == Kind::F32 {
            let dst = std::slice::from_raw_parts_mut(target::<[f32; 2]>(new).0, n);
            for (o, (&r, &i)) in dst.iter_mut().zip(re.as_slice().iter().zip(im.as_slice())) {
                *o = [r as f32, i as f32];
            }
        } else {
            let dst = std::slice::from_raw_parts_mut(target::<[f64; 2]>(new).0, n);
            for (o, (&r, &i)) in dst.iter_mut().zip(re.as_slice().iter().zip(im.as_slice())) {
                *o = [r, i];
            }
        }
        Some(new)
    }
}

/// Releases a watched `res` if any FP error occurred.
unsafe fn finish_watched(errors: c_int, res: Option<Output>) -> Output {
    if errors != 0 {
        if let Some(Some(obj)) = res
            && !obj.is_null()
        {
            unsafe { ffi::Py_DECREF(obj) };
        }
        return None;
    }
    res?
}

/// Runs `f` with GIL detached when `work` is large (reusing `linalg::watched`).
unsafe fn run_f64<R>(
    py: Python<'_>,
    work: usize,
    f: impl FnOnce() -> numers::Result<R>,
) -> Option<R> {
    let mut out = None;
    unsafe { watched(py, Kind::Bool, work, || out = Some(f())) };
    out?.ok()
}

// =========================================================================
// Native `by_core` path on `numers::DynArray` / `numers::linalg_dyn`
// =========================================================================

enum CoreInput {
    Array(numers::DynArray, c_int),
    Bool(bool),
    Int(i64),
    Float(f64),
}

impl CoreInput {
    fn as_arg(&self) -> numers::linalg_dyn::DynArg<'_> {
        match self {
            CoreInput::Array(a, _) => numers::linalg_dyn::DynArg::Array(a),
            CoreInput::Bool(b) => numers::linalg_dyn::DynArg::Bool(*b),
            CoreInput::Int(v) => numers::linalg_dyn::DynArg::Int(*v),
            CoreInput::Float(v) => numers::linalg_dyn::DynArg::Float(*v),
        }
    }

    fn shape(&self) -> &[usize] {
        match self {
            CoreInput::Array(a, _) => a.shape(),
            _ => &[],
        }
    }
}

unsafe fn core_input(py: Python<'_>, obj: *mut PyObject) -> Option<CoreInput> {
    if obj.is_null() {
        return None;
    }
    unsafe {
        if ffi::PyBool_Check(obj) != 0 {
            return Some(CoreInput::Bool(obj == ffi::Py_True()));
        }
        if ffi::PyLong_CheckExact(obj) != 0 {
            let mut overflow = 0;
            let v = ffi::PyLong_AsLongLongAndOverflow(obj, &mut overflow);
            return (overflow == 0).then_some(CoreInput::Int(v));
        }
        if ffi::PyFloat_CheckExact(obj) != 0 {
            return Some(CoreInput::Float(ffi::PyFloat_AsDouble(obj)));
        }
        let borrowed = Borrowed::from_ptr(py, obj);
        let (arr, num) = crate::bridge::operand(borrowed.as_any())?;
        Some(CoreInput::Array(arr, num))
    }
}

unsafe fn core_dyn_array(py: Python<'_>, obj: *mut PyObject) -> Option<numers::DynArray> {
    if obj.is_null() {
        return None;
    }
    let borrowed = unsafe { Borrowed::from_ptr(py, obj) };
    crate::bridge::dyn_array(borrowed.as_any())
}

fn common_input_num(inputs: &[CoreInput]) -> Option<(Vec<numers::DType>, Option<c_int>)> {
    let mut dtypes = Vec::new();
    let mut nums = Vec::new();
    for inp in inputs {
        if let CoreInput::Array(a, n) = inp {
            dtypes.push(a.dtype());
            nums.push(*n);
        }
    }
    if dtypes.is_empty() {
        return None;
    }
    if dtypes
        .iter()
        .zip(&nums)
        .all(|(&d, &n)| crate::bridge::type_num(d) == Some(n))
    {
        return Some((dtypes, None));
    }
    let first = (dtypes[0], nums[0]);
    if dtypes.iter().zip(&nums).all(|(&d, &n)| (d, n) == first) {
        return Some((dtypes, Some(first.1)));
    }
    None
}

unsafe fn parse_dtype_dyn(
    py: Python<'_>,
    dtype_o: *mut PyObject,
) -> Option<(numers::DType, Option<c_int>)> {
    use numers::DType;
    if dtype_o.is_null() {
        return None;
    }
    let b = unsafe { Borrowed::from_ptr(py, dtype_o) };
    if let Ok(pd) = b.cast::<crate::native::PyDType>() {
        let pd = pd.get();
        return Some((pd.0, (pd.1 != -1).then_some(pd.1)));
    }
    let long_64 = size_of::<std::ffi::c_long>() == 8;
    if unsafe { ffi::PyUnicode_CheckExact(dtype_o) } != 0 {
        let s = b.extract::<String>().ok()?;
        if long_64
            && matches!(
                s.as_str(),
                "q" | "Q" | "=q" | "=Q" | "<q" | "<Q" | "longlong" | "ulonglong"
            )
        {
            return None;
        }
        return Some((DType::parse(&s).ok()?, None));
    }
    if unsafe { ffi::PyType_Check(dtype_o) } != 0 {
        let mod_name: String = b.getattr("__module__").ok()?.extract().ok()?;
        let name: String = b.getattr("__name__").ok()?.extract().ok()?;
        if mod_name == "builtins" {
            return match name.as_str() {
                "float" => Some((DType::F64, None)),
                "int" => Some((DType::parse("int").ok()?, None)),
                "bool" => Some((DType::Bool, None)),
                _ => None,
            };
        }
        if mod_name == "numpy" {
            if long_64 && matches!(name.as_str(), "longlong" | "ulonglong") {
                return None;
            }
            return Some((DType::parse(&name).ok()?, None));
        }
        return None;
    }
    let bo: String = b.getattr("byteorder").ok()?.extract().ok()?;
    let swapped = if cfg!(target_endian = "little") {
        ">"
    } else {
        "<"
    };
    if bo == swapped {
        return None;
    }
    let name: String = b.getattr("name").ok()?.extract().ok()?;
    let num: c_int = b.getattr("num").ok()?.extract().ok()?;
    let d = DType::parse(&name).ok()?;
    Some((d, Some(num)))
}

unsafe fn parse_einsum_dyn_args(
    py: Python<'_>,
    args: &[*mut PyObject],
) -> Option<(EinsumSpec, Vec<CoreInput>)> {
    unsafe {
        if args.is_empty() {
            return None;
        }
        if ffi::PyUnicode_CheckExact(args[0]) != 0 {
            if args.len() < 2 {
                return None;
            }
            let subs = Borrowed::from_ptr(py, args[0]).extract::<String>().ok()?;
            let mut ops = Vec::with_capacity(args.len() - 1);
            for &a in &args[1..] {
                ops.push(core_input(py, a)?);
            }
            let shapes: Vec<&[usize]> = ops.iter().map(CoreInput::shape).collect();
            let spec = parse_subscripts(&subs, &shapes).ok()?;
            return Some((spec, ops));
        }
        let n_pairs = args.len() / 2;
        if n_pairs == 0 {
            return None;
        }
        let has_out = args.len() % 2 == 1;
        let mut ops = Vec::with_capacity(n_pairs);
        let mut raw_subs: Vec<(Vec<i64>, Vec<i64>, bool)> = Vec::with_capacity(n_pairs);
        let parse_sublist = |obj: *mut PyObject| -> Option<(Vec<i64>, Vec<i64>, bool)> {
            if ffi::PyList_CheckExact(obj) == 0 && ffi::PyTuple_CheckExact(obj) == 0 {
                return None;
            }
            let elems = items(obj)?;
            let mut left = Vec::new();
            let mut right = Vec::new();
            let mut saw_ell = false;
            let ell = ffi::Py_Ellipsis();
            for item in elems {
                if item == ell {
                    if saw_ell {
                        return None;
                    }
                    saw_ell = true;
                } else {
                    let v = integer(item)?;
                    if !(0..52).contains(&v) {
                        return None;
                    }
                    if saw_ell {
                        right.push(v);
                    } else {
                        left.push(v);
                    }
                }
            }
            Some((left, right, saw_ell))
        };
        let mut max_ell = 0usize;
        let mut ell_shapes: Vec<Vec<usize>> = Vec::with_capacity(n_pairs);
        for i in 0..n_pairs {
            let op = core_input(py, args[2 * i])?;
            let (l, r, has_ell) = parse_sublist(args[2 * i + 1])?;
            let exp_len = l.len() + r.len();
            let ndim = op.shape().len();
            if has_ell {
                if ndim < exp_len {
                    return None;
                }
                let ell_nd = ndim - exp_len;
                max_ell = max_ell.max(ell_nd);
                ell_shapes.push(op.shape()[l.len()..l.len() + ell_nd].to_vec());
            } else {
                if ndim != exp_len {
                    return None;
                }
                ell_shapes.push(Vec::new());
            }
            ops.push(op);
            raw_subs.push((l, r, has_ell));
        }

        let mut ell_dims = vec![1usize; max_ell];
        for es in &ell_shapes {
            let lead = max_ell - es.len();
            for (d, &sz) in ell_dims[lead..].iter_mut().zip(es) {
                if *d == 1 {
                    *d = sz;
                } else if sz != 1 && sz != *d {
                    return None;
                }
            }
        }

        let mut dim_sizes = ell_dims;
        let mut label_chars = vec!['.'; max_ell];
        let mut int_to_id: BTreeMap<i64, usize> = BTreeMap::new();
        let mut int_counts: BTreeMap<i64, usize> = BTreeMap::new();
        let mut inputs = Vec::with_capacity(n_pairs);
        let mut input_strs = Vec::with_capacity(n_pairs);
        let label_for = |idx: usize| -> char {
            const ALPHA: &[u8] = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ";
            *ALPHA.get(idx).unwrap_or(&b'?') as char
        };

        for i in 0..n_pairs {
            let (l, r, has_ell) = &raw_subs[i];
            let sh = ops[i].shape();
            let ell_nd = ell_shapes[i].len();
            let ell_offset = max_ell - ell_nd;
            let mut ids = Vec::with_capacity(l.len() + ell_nd + r.len());
            let mut s = String::new();
            for (pos, &lbl) in l.iter().enumerate() {
                let sz = sh[pos];
                let id = *int_to_id.entry(lbl).or_insert_with(|| {
                    let nid = dim_sizes.len();
                    dim_sizes.push(sz);
                    label_chars.push(label_for(nid - max_ell));
                    nid
                });
                if dim_sizes[id] != sz {
                    return None;
                }
                *int_counts.entry(lbl).or_insert(0) += 1;
                ids.push(id);
                s.push(label_chars[id]);
            }
            if *has_ell {
                s.push_str("...");
                for d in 0..ell_nd {
                    ids.push(ell_offset + d);
                }
            }
            for (pos, &lbl) in r.iter().enumerate() {
                let sz = sh[l.len() + ell_nd + pos];
                let id = *int_to_id.entry(lbl).or_insert_with(|| {
                    let nid = dim_sizes.len();
                    dim_sizes.push(sz);
                    label_chars.push(label_for(nid - max_ell));
                    nid
                });
                if dim_sizes[id] != sz {
                    return None;
                }
                *int_counts.entry(lbl).or_insert(0) += 1;
                ids.push(id);
                s.push(label_chars[id]);
            }
            inputs.push(ids);
            input_strs.push(s);
        }

        let mut output = Vec::new();
        let mut output_str = String::new();
        if has_out {
            let (rl, rr, r_ell) = parse_sublist(*args.last().unwrap())?;
            if !r_ell && max_ell > 0 {
                return None;
            }
            let mut seen = vec![false; dim_sizes.len()];
            for &lbl in &rl {
                let &id = int_to_id.get(&lbl)?;
                if std::mem::replace(&mut seen[id], true) {
                    return None;
                }
                output.push(id);
                output_str.push(label_chars[id]);
            }
            if r_ell {
                output_str.push_str("...");
                output.extend(0..max_ell);
            }
            for &lbl in &rr {
                let &id = int_to_id.get(&lbl)?;
                if std::mem::replace(&mut seen[id], true) {
                    return None;
                }
                output.push(id);
                output_str.push(label_chars[id]);
            }
        } else {
            if max_ell > 0 {
                output_str.push_str("...");
                output.extend(0..max_ell);
            }
            for (lbl, cnt) in int_counts {
                if cnt == 1 {
                    let id = int_to_id[&lbl];
                    output.push(id);
                    output_str.push(label_chars[id]);
                }
            }
        }

        Some((
            EinsumSpec {
                inputs,
                output,
                dim_sizes,
                label_chars,
                input_strs,
                output_str,
            },
            ops,
        ))
    }
}

fn core_casting(c: Casting) -> numers::Casting {
    match c {
        Casting::No => numers::Casting::No,
        Casting::Equiv => numers::Casting::Equiv,
        Casting::Safe => numers::Casting::Safe,
        Casting::SameKind => numers::Casting::SameKind,
        Casting::Unsafe => numers::Casting::Unsafe,
    }
}

unsafe fn kron_by_core(py: Python<'_>, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let [a_o, b_o] = arguments([c"a", c"b"], 2, args, named)?;
        let (a_in, b_in) = (core_input(py, a_o)?, core_input(py, b_o)?);
        let inputs = [a_in, b_in];
        let (in_dtypes, in_num) = common_input_num(&inputs)?;
        let args_dyn: Vec<_> = inputs.iter().map(CoreInput::as_arg).collect();
        let run = numers::linalg_dyn::common_multiply_args(&args_dyn).ok()?;
        let float = matches!(run, numers::DType::F32 | numers::DType::F64);
        let work = inputs[0]
            .shape()
            .iter()
            .product::<usize>()
            .saturating_mul(inputs[1].shape().iter().product());
        let (res, errors) = watched_core(py, float, work, || {
            numers::linalg_dyn::kron(args_dyn[0], args_dyn[1])
        });
        if errors != 0 {
            return None;
        }
        let res = res.ok()?;
        let out_num = output_num(res.dtype(), &in_dtypes, in_num);
        dyn_to_py(py, res, out_num, true)
    }
}

unsafe fn tensordot_by_core(
    py: Python<'_>,
    a_o: *mut PyObject,
    b_o: *mut PyObject,
    axes_o: *mut PyObject,
) -> Output {
    if a_o.is_null() || b_o.is_null() {
        return None;
    }
    let (arrays, in_num) = unsafe { common_num(py, &[a_o, b_o]) }?;
    let [a, b] = arrays.as_slice() else {
        return None;
    };
    let (ax_a, ax_b) = unsafe { parse_tensordot_axes(axes_o, a.ndim(), b.ndim()) }?;
    let run = numers::linalg_dyn::common_multiply_dtype(&[a.dtype(), b.dtype()])?;
    let float = matches!(run, numers::DType::F32 | numers::DType::F64);
    let work = a.len().saturating_mul(b.len());
    let (res, errors) = unsafe {
        watched_core(py, float, work, || {
            numers::linalg_dyn::tensordot(a, b, &ax_a, &ax_b)
        })
    };
    if errors != 0 {
        return None;
    }
    let res = res.ok()?;
    let out_num = output_num(res.dtype(), &[a.dtype(), b.dtype()], in_num);
    dyn_to_py(py, res, out_num, false)
}

unsafe fn vecdot_by_core(
    py: Python<'_>,
    a_o: *mut PyObject,
    b_o: *mut PyObject,
    axis_o: *mut PyObject,
    out_o: *mut PyObject,
) -> Output {
    let axis = if axis_o.is_null() {
        -1
    } else {
        unsafe { integer(axis_o) }?
    };
    let (arrays, in_num) = unsafe { common_num(py, &[a_o, b_o]) }?;
    let [a, b] = arrays.as_slice() else {
        return None;
    };
    let out_target = if out_o.is_null() {
        None
    } else {
        Some(unsafe { check_out_core(py, out_o) }?)
    };
    let run = numers::linalg_dyn::common_multiply_dtype(&[a.dtype(), b.dtype()])?;
    let float = matches!(run, numers::DType::F32 | numers::DType::F64);
    let work = a.len().max(b.len());
    let (res, errors) = unsafe {
        watched_core(py, float, work, || {
            numers::linalg_dyn::vecdot(a, b, axis as isize)
        })
    };
    if errors != 0 {
        return None;
    }
    let res = res.ok()?;
    let out_num = output_num(res.dtype(), &[a.dtype(), b.dtype()], in_num);
    if let Some(ref target) = out_target {
        return unsafe { finish_out_core(out_o, target, &res, out_num) };
    }
    dyn_to_py(py, res, out_num, true)
}

unsafe fn matvec_by_core(
    py: Python<'_>,
    a_o: *mut PyObject,
    b_o: *mut PyObject,
    out_o: *mut PyObject,
) -> Output {
    let (arrays, in_num) = unsafe { common_num(py, &[a_o, b_o]) }?;
    let [a, b] = arrays.as_slice() else {
        return None;
    };
    let out_target = if out_o.is_null() {
        None
    } else {
        Some(unsafe { check_out_core(py, out_o) }?)
    };
    let run = numers::linalg_dyn::common_multiply_dtype(&[a.dtype(), b.dtype()])?;
    let float = matches!(run, numers::DType::F32 | numers::DType::F64);
    let work = a.len();
    let (res, errors) =
        unsafe { watched_core(py, float, work, || numers::linalg_dyn::matvec(a, b)) };
    if errors != 0 {
        return None;
    }
    let res = res.ok()?;
    let out_num = output_num(res.dtype(), &[a.dtype(), b.dtype()], in_num);
    if let Some(ref target) = out_target {
        return unsafe { finish_out_core(out_o, target, &res, out_num) };
    }
    dyn_to_py(py, res, out_num, false)
}

unsafe fn vecmat_by_core(
    py: Python<'_>,
    a_o: *mut PyObject,
    b_o: *mut PyObject,
    out_o: *mut PyObject,
) -> Output {
    let (arrays, in_num) = unsafe { common_num(py, &[a_o, b_o]) }?;
    let [a, b] = arrays.as_slice() else {
        return None;
    };
    let out_target = if out_o.is_null() {
        None
    } else {
        Some(unsafe { check_out_core(py, out_o) }?)
    };
    let run = numers::linalg_dyn::common_multiply_dtype(&[a.dtype(), b.dtype()])?;
    let float = matches!(run, numers::DType::F32 | numers::DType::F64);
    let work = b.len();
    let (res, errors) =
        unsafe { watched_core(py, float, work, || numers::linalg_dyn::vecmat(a, b)) };
    if errors != 0 {
        return None;
    }
    let res = res.ok()?;
    let out_num = output_num(res.dtype(), &[a.dtype(), b.dtype()], in_num);
    if let Some(ref target) = out_target {
        return unsafe { finish_out_core(out_o, target, &res, out_num) };
    }
    dyn_to_py(py, res, out_num, false)
}

unsafe fn einsum_by_core(py: Python<'_>, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let mut out_o = null_mut();
        let mut dtype_o = null_mut();
        let mut order_o = null_mut();
        let mut casting_o = null_mut();
        let mut opt_o = null_mut();
        for &(k, v) in named {
            let eq = |s: &CStr| ffi::PyUnicode_CompareWithASCIIString(k, s.as_ptr()) == 0;
            if eq(c"out") {
                out_o = v;
            } else if eq(c"dtype") {
                dtype_o = v;
            } else if eq(c"order") {
                order_o = v;
            } else if eq(c"casting") {
                casting_o = v;
            } else if eq(c"optimize") {
                opt_o = v;
            } else {
                return None;
            }
        }
        out_o = none_is_null(out_o);
        let opt = parse_optimize(opt_o, EinsumOptimize::None)?;
        let casting = parse_casting(casting_o, Casting::Safe)?;
        let order = if order_o.is_null() || is_text(order_o, &[c"K", c"k"]) {
            b'K'
        } else if is_text(order_o, &[c"A", c"a"]) {
            b'A'
        } else if is_text(order_o, &[c"C", c"c"]) {
            b'C'
        } else if is_text(order_o, &[c"F", c"f"]) {
            b'F'
        } else {
            return None;
        };

        let (spec, inputs) = parse_einsum_dyn_args(py, args)?;
        let (in_dtypes, in_num) = common_input_num(&inputs)?;
        let out_target = if out_o.is_null() {
            None
        } else {
            Some(check_out_core(py, out_o)?)
        };
        let (dtype_override, explicit_num) = if !none_is_null(dtype_o).is_null() {
            let (d, n) = parse_dtype_dyn(py, dtype_o)?;
            (Some(d), n)
        } else if let Some((ref out_arr, out_num)) = out_target {
            (Some(out_arr.dtype()), Some(out_num))
        } else {
            (None, None)
        };
        let dyn_args: Vec<_> = inputs.iter().map(CoreInput::as_arg).collect();
        let common_dt = numers::linalg_dyn::common_multiply_args(&dyn_args).ok()?;
        let run_dt = dtype_override.unwrap_or(common_dt);
        let float = matches!(run_dt, numers::DType::F32 | numers::DType::F64);
        let work: usize = spec.dim_sizes.iter().product();
        let (res, errors) = watched_core(py, float, work, || {
            numers::linalg_dyn::einsum(
                &spec,
                &dyn_args,
                opt,
                order,
                dtype_override,
                core_casting(casting),
            )
        });
        if errors != 0 {
            return None;
        }
        let res = res.ok()?;
        let out_num = explicit_num.or_else(|| output_num(res.dtype(), &in_dtypes, in_num));
        if let Some(ref target) = out_target {
            return finish_out_core(out_o, target, &res, out_num);
        }
        dyn_to_py(py, res, out_num, true)
    }
}

unsafe fn einsum_path_by_core(py: Python<'_>, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let mut opt_o = null_mut();
        let mut call_o = null_mut();
        for &(k, v) in named {
            let eq = |s: &CStr| ffi::PyUnicode_CompareWithASCIIString(k, s.as_ptr()) == 0;
            if eq(c"optimize") {
                opt_o = v;
            } else if eq(c"einsum_call") {
                call_o = v;
            } else {
                return None;
            }
        }
        if flag(none_is_null(call_o))? {
            return None;
        }
        let opt = parse_optimize(opt_o, EinsumOptimize::Greedy)?;
        let (spec, _ops) = parse_einsum_dyn_args(py, args)?;
        let path = numers::einsum_path(&spec, opt);
        let made = (|| -> PyResult<*mut PyObject> {
            let list = PyList::empty(py);
            list.append(PyString::new(py, "einsum_path"))?;
            for step in &path.steps {
                let tup = PyTuple::new(py, step.iter().copied())?;
                list.append(tup)?;
            }
            let report = PyString::new(py, &path.report);
            Ok(PyTuple::new(py, [list.into_any(), report.into_any()])?.into_ptr())
        })();
        match made {
            Ok(p) => Some(p),
            Err(e) => {
                e.restore(py);
                Some(null_mut())
            }
        }
    }
}

pub(crate) unsafe fn by_core(
    py: Python<'_>,
    t: &Types,
    name: &str,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    use numers::linalg_dyn;
    unsafe {
        match name {
            "kron" => kron_by_core(py, args, named),
            "tensordot" => {
                let [a, b, axes] = arguments([c"a", c"b", c"axes"], 3, args, named)?;
                tensordot_by_core(py, a, b, axes)
            }
            "linalg.tensordot" => {
                let [axes] = kw_only(2, [c"axes"], args, named)?;
                tensordot_by_core(py, args[0], args[1], axes)
            }
            "vecdot" => {
                let [a, b, out, axis] = arguments([c"x1", c"x2", c"out", c"axis"], 2, args, named)?;
                if a.is_null() || b.is_null() {
                    return None;
                }
                vecdot_by_core(py, a, b, axis, none_is_null(out))
            }
            "linalg.vecdot" => {
                let [axis] = kw_only(2, [c"axis"], args, named)?;
                vecdot_by_core(py, args[0], args[1], axis, null_mut())
            }
            "matvec" => {
                let [a, b, out] = arguments([c"x1", c"x2", c"out"], 2, args, named)?;
                if a.is_null() || b.is_null() {
                    return None;
                }
                matvec_by_core(py, a, b, none_is_null(out))
            }
            "vecmat" => {
                let [a, b, out] = arguments([c"x1", c"x2", c"out"], 2, args, named)?;
                if a.is_null() || b.is_null() {
                    return None;
                }
                vecmat_by_core(py, a, b, none_is_null(out))
            }
            "einsum" => einsum_by_core(py, args, named),
            "einsum_path" => einsum_path_by_core(py, args, named),
            "cond" => {
                let [x_o, p_o] = arguments([c"x", c"p"], 2, args, named)?;
                let p = if none_is_null(p_o).is_null() {
                    None
                } else {
                    Some(parse_matrix_norm_ord(p_o)?)
                };
                let x = core_dyn_array(py, x_o)?;
                let work = x
                    .len()
                    .saturating_mul(x.shape().last().copied().unwrap_or(1));
                let (res, _) = watched_core(py, false, work, move || linalg_dyn::cond(&x, p));
                dyn_to_py(py, res.ok()?, None, true)
            }
            "linalg.cross" => {
                let [axis_o] = kw_only(2, [c"axis"], args, named)?;
                let axis = if axis_o.is_null() {
                    -1
                } else {
                    integer(axis_o)?
                };
                let (arrays, in_num) = common_num(py, &[args[0], args[1]])?;
                let [a, b] = arrays.as_slice() else {
                    return None;
                };
                let run = linalg_dyn::common_multiply_dtype(&[a.dtype(), b.dtype()])?;
                let float = matches!(run, numers::DType::F32 | numers::DType::F64);
                let work = a.len().max(b.len());
                let (res, errors) =
                    watched_core(py, float, work, || linalg_dyn::cross(a, b, axis as isize));
                if errors != 0 {
                    return None;
                }
                let res = res.ok()?;
                let out_num = output_num(res.dtype(), &[a.dtype(), b.dtype()], in_num);
                dyn_to_py(py, res, out_num, false)
            }
            "linalg.diagonal" => {
                let [off_o] = kw_only(1, [c"offset"], args, named)?;
                let offset = if off_o.is_null() {
                    0
                } else {
                    integer(off_o)? as isize
                };
                let (arrays, in_num) = common_num(py, &[args[0]])?;
                let [a] = arrays.as_slice() else {
                    return None;
                };
                if matches!(a.dtype(), numers::DType::Opaque { .. }) {
                    return None;
                }
                let res = linalg_dyn::diagonal(a, offset, -2, -1).ok()?;
                dyn_to_py(py, res, in_num, false)
            }
            "eig" => {
                let [a_o] = arguments([c"a"], 1, args, named)?;
                let a = core_dyn_array(py, a_o)?;
                let work = a
                    .len()
                    .saturating_mul(a.shape().last().copied().unwrap_or(1));
                let (res, _) = watched_core(py, false, work, move || linalg_dyn::eig(&a));
                let (vals, vecs) = res.ok()?;
                let vals_p = crate::bridge::to_python(py, vals, None, false)
                    .ok()?
                    .into_ptr();
                let vecs_p = match crate::bridge::to_python(py, vecs, None, false) {
                    Ok(v) => v.into_ptr(),
                    Err(e) => {
                        ffi::Py_DECREF(vals_p);
                        e.restore(py);
                        return Some(null_mut());
                    }
                };
                Some(linalg_tuple(py, Some("EigResult"), &[vals_p, vecs_p]))
            }
            "eigvals" => {
                let [a_o] = arguments([c"a"], 1, args, named)?;
                let a = core_dyn_array(py, a_o)?;
                let work = a
                    .len()
                    .saturating_mul(a.shape().last().copied().unwrap_or(1));
                let (res, _) = watched_core(py, false, work, move || linalg_dyn::eigvals(&a));
                dyn_to_py(py, res.ok()?, None, false)
            }
            "linalg.matmul" => {
                if args.len() != 2 || !named.is_empty() {
                    return None;
                }
                product_by_core(py, t, Product::Matmul, args, None)
            }
            "matrix_norm" => {
                let [keepdims_o, ord_o] = kw_only(1, [c"keepdims", c"ord"], args, named)?;
                let keepdims = flag(none_is_null(keepdims_o))?;
                let ord = parse_matrix_norm_ord(ord_o)?;
                let x = core_dyn_array(py, args[0])?;
                let work = x.len();
                let (res, _) = watched_core(py, false, work, move || {
                    linalg_dyn::matrix_norm(&x, ord, keepdims)
                });
                dyn_to_py(py, res.ok()?, None, !keepdims)
            }
            "matrix_power" => {
                let [a_o, n_o] = arguments([c"a", c"n"], 2, args, named)?;
                if a_o.is_null() || n_o.is_null() {
                    return None;
                }
                let n = integer(n_o)?;
                let (arrays, in_num) = common_num(py, &[a_o])?;
                let [a] = arrays.as_slice() else {
                    return None;
                };
                let float = n >= 0 && matches!(a.dtype(), numers::DType::F32 | numers::DType::F64);
                let work = a
                    .len()
                    .saturating_mul(a.shape().last().copied().unwrap_or(1));
                let (res, errors) =
                    watched_core(py, float, work, || linalg_dyn::matrix_power(a, n));
                if n >= 0 && errors != 0 {
                    return None;
                }
                let res = res.ok()?;
                let out_num = (n >= 0).then_some(in_num).flatten();
                dyn_to_py(py, res, out_num, false)
            }
            "linalg.matrix_transpose" => {
                if args.len() != 1 || !named.is_empty() {
                    return None;
                }
                let (arrays, in_num) = common_num(py, &[args[0]])?;
                let [a] = arrays.as_slice() else {
                    return None;
                };
                if matches!(a.dtype(), numers::DType::Opaque { .. }) {
                    return None;
                }
                let res = linalg_dyn::matrix_transpose(a).ok()?;
                dyn_to_py(py, res, in_num, false)
            }
            "multi_dot" => {
                let [arrays_o, out_o] = arguments([c"arrays", c"out"], 1, args, named)?;
                if arrays_o.is_null()
                    || (ffi::PyList_CheckExact(arrays_o) == 0
                        && ffi::PyTuple_CheckExact(arrays_o) == 0)
                {
                    return None;
                }
                let elems = items(arrays_o)?;
                if elems.len() < 2 {
                    return None;
                }
                let (arrays, in_num) = common_num(py, &elems)?;
                let dtypes: Vec<_> = arrays.iter().map(|a| a.dtype()).collect();
                let run = linalg_dyn::common_multiply_dtype(&dtypes)?;
                let out_o = none_is_null(out_o);
                let out_target = if out_o.is_null() {
                    None
                } else {
                    Some(check_out_core(py, out_o)?)
                };
                let float = matches!(run, numers::DType::F32 | numers::DType::F64);
                let work: usize = arrays.iter().map(|a| a.len()).sum();
                let (res, errors) = watched_core(py, float, work, || {
                    let refs: Vec<&_> = arrays.iter().collect();
                    linalg_dyn::multi_dot(&refs)
                });
                if errors != 0 {
                    return None;
                }
                let res = res.ok()?;
                let out_num = output_num(res.dtype(), &dtypes, in_num);
                if let Some(ref target) = out_target {
                    return finish_out_core(out_o, target, &res, out_num);
                }
                dyn_to_py(py, res, out_num, true)
            }
            "linalg.outer" => {
                if args.len() != 2 || !named.is_empty() {
                    return None;
                }
                outer_by_core(py, args)
            }
            "tensorinv" => {
                let [a_o, ind_o] = arguments([c"a", c"ind"], 2, args, named)?;
                if a_o.is_null() {
                    return None;
                }
                let ind = if ind_o.is_null() {
                    2
                } else {
                    usize::try_from(integer(ind_o)?).ok()?
                };
                let a = core_dyn_array(py, a_o)?;
                if ind == 0 || ind > a.ndim() {
                    return None;
                }
                let n: usize = a.shape()[..ind].iter().product();
                let (res, _) = watched_core(py, false, n.saturating_pow(3), move || {
                    linalg_dyn::tensorinv(&a, ind)
                });
                dyn_to_py(py, res.ok()?, None, false)
            }
            "tensorsolve" => {
                let [a_o, b_o, axes_o] = arguments([c"a", c"b", c"axes"], 3, args, named)?;
                let axes = if none_is_null(axes_o).is_null() {
                    None
                } else if ffi::PyLong_CheckExact(axes_o) != 0 {
                    Some(vec![integer(axes_o)? as isize])
                } else if ffi::PyList_CheckExact(axes_o) != 0
                    || ffi::PyTuple_CheckExact(axes_o) != 0
                {
                    Some(
                        integers(axes_o)?
                            .into_iter()
                            .map(|v| v as isize)
                            .collect::<Vec<_>>(),
                    )
                } else {
                    return None;
                };
                let (a, b) = (core_dyn_array(py, a_o)?, core_dyn_array(py, b_o)?);
                let work = b.len().saturating_pow(3);
                let (res, _) = watched_core(py, false, work, move || {
                    linalg_dyn::tensorsolve(&a, &b, axes.as_deref())
                });
                dyn_to_py(py, res.ok()?, None, false)
            }
            "linalg.trace" => {
                let [off_o, dtype_o] = kw_only(1, [c"offset", c"dtype"], args, named)?;
                let offset = if off_o.is_null() {
                    0
                } else {
                    integer(off_o)? as isize
                };
                let (arrays, in_num) = common_num(py, &[args[0]])?;
                let [a] = arrays.as_slice() else {
                    return None;
                };
                let (dt, dt_num) = if none_is_null(dtype_o).is_null() {
                    (None, None)
                } else {
                    let (d, n) = parse_dtype_dyn(py, dtype_o)?;
                    (Some(d), n)
                };
                let res = linalg_dyn::trace(a, offset, -2, -1, dt).ok()?;
                let out_num = if dt.is_some() {
                    dt_num
                } else {
                    output_num(res.dtype(), &[a.dtype()], in_num)
                };
                dyn_to_py(py, res, out_num, true)
            }
            "vector_norm" => {
                let [axis_o, keepdims_o, ord_o] =
                    kw_only(1, [c"axis", c"keepdims", c"ord"], args, named)?;
                let keepdims = flag(none_is_null(keepdims_o))?;
                let ord = if none_is_null(ord_o).is_null() {
                    2.0
                } else if ffi::PyLong_CheckExact(ord_o) != 0 {
                    integer(ord_o)? as f64
                } else if ffi::PyFloat_CheckExact(ord_o) != 0 {
                    ffi::PyFloat_AsDouble(ord_o)
                } else {
                    return None;
                };
                let x = core_dyn_array(py, args[0])?;
                let ndim = x.ndim();
                let axis_o = none_is_null(axis_o);
                let axes: Vec<usize> = if axis_o.is_null() {
                    (0..ndim).collect()
                } else if ffi::PyLong_CheckExact(axis_o) != 0 {
                    vec![position(integer(axis_o)?, ndim)?]
                } else if ffi::PyTuple_CheckExact(axis_o) != 0 {
                    let n = ffi::PyTuple_Size(axis_o);
                    let mut v = Vec::with_capacity(n as usize);
                    for i in 0..n {
                        v.push(position(integer(ffi::PyTuple_GetItem(axis_o, i))?, ndim)?);
                    }
                    v
                } else {
                    return None;
                };
                let work = x.len();
                let (res, _) = watched_core(py, false, work, move || {
                    linalg_dyn::vector_norm(&x, &axes, keepdims, ord)
                });
                dyn_to_py(py, res.ok()?, None, !keepdims)
            }
            _ => None,
        }
    }
}

// =========================================================================
// Top-level `numpy` functions (7)
// =========================================================================

/// `numpy.kron(a, b)`
pub unsafe fn kron(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        if t.native {
            return by_core(py, t, "kron", args, named);
        }
        let [a_o, b_o] = arguments([c"a", c"b"], 2, args, named)?;
        if a_o.is_null() || b_o.is_null() {
            return None;
        }
        let mut ops = [Operand::new(py, t, a_o)?, Operand::new(py, t, b_o)?];
        let nd = ops[0].ndim.max(ops[1].ndim);
        if nd > MAX_NDIM {
            return None;
        }
        let (kind, type_num) = common(Op::Multiply, &ops)?;
        for x in &mut ops {
            x.settle(kind)?;
            x.convert(kind);
        }
        let [a, b] = &ops;
        let work = a.shape().iter().product::<usize>() * b.shape().iter().product::<usize>();
        let mut res: Option<Output> = None;
        let errors = watched(py, kind, work, || {
            with_type!(kind, T => {
                if let (Some(va), Some(vb)) = (view_of::<T>(a), view_of::<T>(b)) {
                    res = numers::kron(&va, &vb).ok().map(|arr| to_py(py, t, type_num, arr, true, 0));
                }
            });
        });
        finish_watched(errors, res)
    }
}

unsafe fn parse_tensordot_axes(
    axes_o: *mut PyObject,
    nda: usize,
    ndb: usize,
) -> Option<(Vec<usize>, Vec<usize>)> {
    unsafe {
        if axes_o.is_null() {
            if nda < 2 || ndb < 2 {
                return None;
            }
            return Some(((nda - 2..nda).collect(), (0..2).collect()));
        }
        if ffi::PyLong_CheckExact(axes_o) != 0 {
            let n = usize::try_from(integer(axes_o)?).ok()?;
            if n > nda || n > ndb {
                return None;
            }
            return Some(((nda - n..nda).collect(), (0..n).collect()));
        }
        let pair = items(axes_o)?;
        if pair.len() != 2
            || (ffi::PyList_CheckExact(axes_o) == 0 && ffi::PyTuple_CheckExact(axes_o) == 0)
        {
            return None;
        }
        let parse_side = |o: *mut PyObject, nd: usize| -> Option<Vec<usize>> {
            if ffi::PyLong_CheckExact(o) != 0 {
                return Some(vec![position(integer(o)?, nd)?]);
            }
            if ffi::PyList_CheckExact(o) == 0 && ffi::PyTuple_CheckExact(o) == 0 {
                return None;
            }
            integers(o)?.into_iter().map(|x| position(x, nd)).collect()
        };
        let ax_a = parse_side(pair[0], nda)?;
        let ax_b = parse_side(pair[1], ndb)?;
        if ax_a.len() != ax_b.len() {
            return None;
        }
        Some((ax_a, ax_b))
    }
}

unsafe fn tensordot_impl(
    py: Python<'_>,
    t: &Types,
    a_o: *mut PyObject,
    b_o: *mut PyObject,
    axes_o: *mut PyObject,
) -> Output {
    unsafe {
        let mut ops = [Operand::new(py, t, a_o)?, Operand::new(py, t, b_o)?];
        let (ax_a, ax_b) = parse_tensordot_axes(axes_o, ops[0].ndim, ops[1].ndim)?;
        let (kind, type_num) = common(Op::Multiply, &ops)?;
        for x in &mut ops {
            x.settle(kind)?;
            x.convert(kind);
        }
        let [a, b] = &ops;
        let work = a.shape().iter().product::<usize>() * b.shape().iter().product::<usize>();
        let mut res: Option<Output> = None;
        let errors = watched(py, kind, work, || {
            with_type!(kind, T => {
                if let (Some(va), Some(vb)) = (view_of::<T>(a), view_of::<T>(b)) {
                    res = numers::tensordot(&va, &vb, &ax_a, &ax_b)
                        .ok()
                        .map(|arr| to_py(py, t, type_num, arr, false, 0));
                }
            });
        });
        finish_watched(errors, res)
    }
}

/// `numpy.tensordot(a, b, axes=2)`
pub unsafe fn tensordot(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe {
        if t.native {
            return by_core(py, t, "tensordot", args, named);
        }
        let [a, b, axes] = arguments([c"a", c"b", c"axes"], 3, args, named)?;
        if a.is_null() || b.is_null() {
            return None;
        }
        tensordot_impl(py, t, a, b, axes)
    }
}

pub(crate) unsafe fn vecdot_impl(
    py: Python<'_>,
    t: &Types,
    a_o: *mut PyObject,
    b_o: *mut PyObject,
    axis_o: *mut PyObject,
    out_o: *mut PyObject,
) -> Output {
    unsafe {
        if t.native {
            return vecdot_by_core(py, a_o, b_o, axis_o, out_o);
        }
        let axis = if axis_o.is_null() {
            -1
        } else {
            integer(axis_o)?
        };
        let mut ops = [Operand::new(py, t, a_o)?, Operand::new(py, t, b_o)?];
        if ops[0].ndim == 0 || ops[1].ndim == 0 {
            return None;
        }
        let (kind, type_num) = common(Op::Multiply, &ops)?;
        for x in &mut ops {
            x.settle(kind)?;
            x.convert(kind);
        }
        let [a, b] = &ops;
        let work = a
            .shape()
            .iter()
            .product::<usize>()
            .max(b.shape().iter().product::<usize>());
        let scalar_if_0d = out_o.is_null();
        let mut res: Option<Output> = None;
        let errors = watched(py, kind, work, || {
            with_type!(kind, T => {
                if let (Some(va), Some(vb)) = (view_of::<T>(a), view_of::<T>(b)) {
                    res = numers::vecdot(&va, &vb, axis as isize)
                        .ok()
                        .map(|arr| to_py(py, t, type_num, arr, scalar_if_0d, 0));
                }
            });
        });
        let obj = finish_watched(errors, res)?;
        if out_o.is_null() {
            Some(obj)
        } else {
            copy_into_out(py, t, out_o, obj)
        }
    }
}

/// `numpy.vecdot`
pub unsafe fn vecdot(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let [a, b, out, axis] = arguments([c"x1", c"x2", c"out", c"axis"], 2, args, named)?;
        if a.is_null() || b.is_null() {
            return None;
        }
        vecdot_impl(py, t, a, b, axis, none_is_null(out))
    }
}

pub(crate) unsafe fn matvec_impl(
    py: Python<'_>,
    t: &Types,
    a_o: *mut PyObject,
    b_o: *mut PyObject,
    out_o: *mut PyObject,
) -> Output {
    unsafe {
        if t.native {
            return matvec_by_core(py, a_o, b_o, out_o);
        }
        let mut ops = [Operand::new(py, t, a_o)?, Operand::new(py, t, b_o)?];
        if ops[0].ndim < 2 || ops[1].ndim < 1 {
            return None;
        }
        let (kind, type_num) = common(Op::Multiply, &ops)?;
        for x in &mut ops {
            x.settle(kind)?;
            x.convert(kind);
        }
        let [a, b] = &ops;
        let work = a.shape().iter().product::<usize>();
        let mut res: Option<Output> = None;
        let errors = watched(py, kind, work, || {
            with_type!(kind, T => {
                if let (Some(va), Some(vb)) = (view_of::<T>(a), view_of::<T>(b)) {
                    res = numers::matvec(&va, &vb)
                        .ok()
                        .map(|arr| to_py(py, t, type_num, arr, false, 0));
                }
            });
        });
        let obj = finish_watched(errors, res)?;
        if out_o.is_null() {
            Some(obj)
        } else {
            copy_into_out(py, t, out_o, obj)
        }
    }
}

/// `numpy.matvec`
pub unsafe fn matvec(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let [a, b, out] = arguments([c"x1", c"x2", c"out"], 2, args, named)?;
        if a.is_null() || b.is_null() {
            return None;
        }
        matvec_impl(py, t, a, b, none_is_null(out))
    }
}

pub(crate) unsafe fn vecmat_impl(
    py: Python<'_>,
    t: &Types,
    a_o: *mut PyObject,
    b_o: *mut PyObject,
    out_o: *mut PyObject,
) -> Output {
    unsafe {
        if t.native {
            return vecmat_by_core(py, a_o, b_o, out_o);
        }
        let mut ops = [Operand::new(py, t, a_o)?, Operand::new(py, t, b_o)?];
        if ops[0].ndim < 1 || ops[1].ndim < 2 {
            return None;
        }
        let (kind, type_num) = common(Op::Multiply, &ops)?;
        for x in &mut ops {
            x.settle(kind)?;
            x.convert(kind);
        }
        let [a, b] = &ops;
        let work = b.shape().iter().product::<usize>();
        let mut res: Option<Output> = None;
        let errors = watched(py, kind, work, || {
            with_type!(kind, T => {
                if let (Some(va), Some(vb)) = (view_of::<T>(a), view_of::<T>(b)) {
                    res = numers::vecmat(&va, &vb)
                        .ok()
                        .map(|arr| to_py(py, t, type_num, arr, false, 0));
                }
            });
        });
        let obj = finish_watched(errors, res)?;
        if out_o.is_null() {
            Some(obj)
        } else {
            copy_into_out(py, t, out_o, obj)
        }
    }
}

/// `numpy.vecmat`
pub unsafe fn vecmat(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let [a, b, out] = arguments([c"x1", c"x2", c"out"], 2, args, named)?;
        if a.is_null() || b.is_null() {
            return None;
        }
        vecmat_impl(py, t, a, b, none_is_null(out))
    }
}

/// Parses `einsum` / `einsum_path` positional arguments into `(spec, operands)`.
unsafe fn parse_einsum_args(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
) -> Option<(EinsumSpec, Vec<Operand>)> {
    unsafe {
        if args.is_empty() {
            return None;
        }
        if ffi::PyUnicode_CheckExact(args[0]) != 0 {
            if args.len() < 2 {
                return None;
            }
            let subs = Bound::from_borrowed_ptr(py, args[0])
                .extract::<String>()
                .ok()?;
            let mut ops = Vec::with_capacity(args.len() - 1);
            for &a in &args[1..] {
                ops.push(Operand::new(py, t, a)?);
            }
            let shapes: Vec<&[usize]> = ops.iter().map(|o| o.shape()).collect();
            let spec = parse_subscripts(&subs, &shapes).ok()?;
            return Some((spec, ops));
        }
        // Interleaved form: op0, sub0, op1, sub1, ..., [out_sub]
        let n_pairs = args.len() / 2;
        if n_pairs == 0 {
            return None;
        }
        let has_out = args.len() % 2 == 1;
        let mut ops = Vec::with_capacity(n_pairs);
        let mut raw_subs: Vec<(Vec<i64>, Vec<i64>, bool)> = Vec::with_capacity(n_pairs);
        let parse_sublist = |obj: *mut PyObject| -> Option<(Vec<i64>, Vec<i64>, bool)> {
            if ffi::PyList_CheckExact(obj) == 0 && ffi::PyTuple_CheckExact(obj) == 0 {
                return None;
            }
            let elems = items(obj)?;
            let mut left = Vec::new();
            let mut right = Vec::new();
            let mut saw_ell = false;
            let ell = ffi::Py_Ellipsis();
            for item in elems {
                if item == ell {
                    if saw_ell {
                        return None;
                    }
                    saw_ell = true;
                } else {
                    let v = integer(item)?;
                    // NumPy has 52 labels, a-z and A-Z, and raises for the rest.
                    if !(0..52).contains(&v) {
                        return None;
                    }
                    if saw_ell {
                        right.push(v);
                    } else {
                        left.push(v);
                    }
                }
            }
            Some((left, right, saw_ell))
        };
        let mut max_ell = 0usize;
        let mut ell_shapes: Vec<Vec<usize>> = Vec::with_capacity(n_pairs);
        for i in 0..n_pairs {
            let op = Operand::new(py, t, args[2 * i])?;
            let (l, r, has_ell) = parse_sublist(args[2 * i + 1])?;
            let exp_len = l.len() + r.len();
            if has_ell {
                if op.ndim < exp_len {
                    return None;
                }
                let ell_nd = op.ndim - exp_len;
                max_ell = max_ell.max(ell_nd);
                ell_shapes.push(op.shape()[l.len()..l.len() + ell_nd].to_vec());
            } else {
                if op.ndim != exp_len {
                    return None;
                }
                ell_shapes.push(Vec::new());
            }
            ops.push(op);
            raw_subs.push((l, r, has_ell));
        }

        let mut ell_dims = vec![1usize; max_ell];
        for es in &ell_shapes {
            let lead = max_ell - es.len();
            for (d, &sz) in ell_dims[lead..].iter_mut().zip(es) {
                if *d == 1 {
                    *d = sz;
                } else if sz != 1 && sz != *d {
                    return None;
                }
            }
        }

        let mut dim_sizes = ell_dims;
        let mut label_chars = vec!['.'; max_ell];
        let mut int_to_id: BTreeMap<i64, usize> = BTreeMap::new();
        let mut int_counts: BTreeMap<i64, usize> = BTreeMap::new();
        let mut inputs = Vec::with_capacity(n_pairs);
        let mut input_strs = Vec::with_capacity(n_pairs);
        let label_for = |idx: usize| -> char {
            const ALPHA: &[u8] = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ";
            *ALPHA.get(idx).unwrap_or(&b'?') as char
        };

        for i in 0..n_pairs {
            let (l, r, has_ell) = &raw_subs[i];
            let sh = ops[i].shape();
            let ell_nd = ell_shapes[i].len();
            let ell_offset = max_ell - ell_nd;
            let mut ids = Vec::with_capacity(l.len() + ell_nd + r.len());
            let mut s = String::new();
            for (pos, &lbl) in l.iter().enumerate() {
                let sz = sh[pos];
                let id = *int_to_id.entry(lbl).or_insert_with(|| {
                    let nid = dim_sizes.len();
                    dim_sizes.push(sz);
                    label_chars.push(label_for(nid - max_ell));
                    nid
                });
                if dim_sizes[id] != sz {
                    return None;
                }
                *int_counts.entry(lbl).or_insert(0) += 1;
                ids.push(id);
                s.push(label_chars[id]);
            }
            if *has_ell {
                s.push_str("...");
                for d in 0..ell_nd {
                    let id = ell_offset + d;
                    ids.push(id);
                }
            }
            for (pos, &lbl) in r.iter().enumerate() {
                let sz = sh[l.len() + ell_nd + pos];
                let id = *int_to_id.entry(lbl).or_insert_with(|| {
                    let nid = dim_sizes.len();
                    dim_sizes.push(sz);
                    label_chars.push(label_for(nid - max_ell));
                    nid
                });
                if dim_sizes[id] != sz {
                    return None;
                }
                *int_counts.entry(lbl).or_insert(0) += 1;
                ids.push(id);
                s.push(label_chars[id]);
            }
            inputs.push(ids);
            input_strs.push(s);
        }

        let mut output = Vec::new();
        let mut output_str = String::new();
        if has_out {
            let (rl, rr, r_ell) = parse_sublist(*args.last().unwrap())?;
            if !r_ell && max_ell > 0 {
                return None;
            }
            let mut seen = vec![false; dim_sizes.len()];
            for &lbl in &rl {
                let &id = int_to_id.get(&lbl)?;
                if std::mem::replace(&mut seen[id], true) {
                    return None;
                }
                output.push(id);
                output_str.push(label_chars[id]);
            }
            if r_ell {
                output_str.push_str("...");
                output.extend(0..max_ell);
            }
            for &lbl in &rr {
                let &id = int_to_id.get(&lbl)?;
                if std::mem::replace(&mut seen[id], true) {
                    return None;
                }
                output.push(id);
                output_str.push(label_chars[id]);
            }
        } else {
            if max_ell > 0 {
                output_str.push_str("...");
                output.extend(0..max_ell);
            }
            for (lbl, cnt) in int_counts {
                if cnt == 1 {
                    let id = int_to_id[&lbl];
                    output.push(id);
                    output_str.push(label_chars[id]);
                }
            }
        }

        Some((
            EinsumSpec {
                inputs,
                output,
                dim_sizes,
                label_chars,
                input_strs,
                output_str,
            },
            ops,
        ))
    }
}

unsafe fn parse_optimize(obj: *mut PyObject, default: EinsumOptimize) -> Option<EinsumOptimize> {
    unsafe {
        if obj.is_null() {
            return Some(default);
        }
        if obj == ffi::Py_False() {
            return Some(EinsumOptimize::None);
        }
        if obj == ffi::Py_True() || is_text(obj, &[c"greedy"]) {
            return Some(EinsumOptimize::Greedy);
        }
        if is_text(obj, &[c"optimal"]) {
            return Some(EinsumOptimize::Optimal);
        }
        None
    }
}

/// NumPy's order "K" for the output of `einsum`: the order in which its iterator over the output
/// labels and then the summed ones walks the operands best.
fn keep_order(spec: &EinsumSpec, ops: &[Operand]) -> Vec<usize> {
    let n_out = spec.output.len();
    let mut labels = spec.output.clone();
    let summed: BTreeSet<usize> = spec.inputs.iter().flatten().copied().collect();
    labels.extend(summed.into_iter().filter(|l| !spec.output.contains(l)));
    if labels.len() > MAX_NDIM {
        return (0..n_out).collect();
    }
    let strides: Vec<Vec<isize>> = ops
        .iter()
        .zip(&spec.inputs)
        .map(|(op, input)| {
            let mut s = vec![0; labels.len()];
            for ((l, &n), &stride) in input.iter().zip(op.shape()).zip(&op.strides) {
                // A repeated label walks the diagonal, a length of 1 does not move.
                if n != 1 {
                    s[labels.iter().position(|x| x == l).expect("a label")] += stride;
                }
            }
            s
        })
        .collect();
    let strides: Vec<&[isize]> = strides.iter().map(Vec::as_slice).collect();
    let order = axis_order(labels.len(), &strides);
    order[..labels.len()]
        .iter()
        .copied()
        .filter(|&a| a < n_out)
        .collect()
}

fn f_contiguous(op: &Operand) -> bool {
    let mut step = op.kind.size() as isize;
    op.shape().contains(&0)
        || op.shape().iter().zip(&op.strides).all(|(&n, &s)| {
            let fits = n == 1 || s == step;
            step *= n as isize;
            fits
        })
}

/// `to_py` for an array whose axes lie in memory in the order `axes`, outermost first.
unsafe fn to_py_laid<T: Element>(
    py: Python<'_>,
    t: &Types,
    type_num: c_int,
    arr: Array<T>,
    scalar_if_0d: bool,
    axes: &[usize],
) -> Output {
    unsafe {
        if axes.is_sorted() {
            return to_py(py, t, type_num, arr, scalar_if_0d, 0);
        }
        // In memory the elements follow the array with its axes moved to `axes`.
        let laid = arr.view().permute(axes).ok()?.to_array();
        let shape = arr.shape();
        let mut strides = [0 as npy_intp; MAX_NDIM];
        let mut step = size_of::<T>() as npy_intp;
        for &axis in axes.iter().rev() {
            strides[axis] = step;
            step *= shape[axis].max(1) as npy_intp;
        }
        let gil = ffi::PyGILState_Ensure();
        let new = PY_ARRAY_API.PyArray_NewFromDescr(
            py,
            t.array,
            PY_ARRAY_API.PyArray_DescrFromType(py, type_num), // stolen
            shape.len() as c_int,
            shape.as_ptr() as *mut npy_intp,
            strides.as_mut_ptr(),
            null_mut(),
            0,
            null_mut(),
        );
        if !new.is_null() {
            let src = laid.as_slice();
            std::ptr::copy_nonoverlapping(src.as_ptr(), target::<T>(new).0, src.len());
        }
        ffi::PyGILState_Release(gil);
        Some(new)
    }
}

/// `numpy.einsum(*operands, out=None, optimize=False, ...)`
pub unsafe fn einsum(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        if t.native {
            return by_core(py, t, "einsum", args, named);
        }
        let mut out_o = null_mut();
        let mut dtype_o = null_mut();
        let mut order_o = null_mut();
        let mut casting_o = null_mut();
        let mut opt_o = null_mut();
        for &(k, v) in named {
            let eq = |s: &CStr| ffi::PyUnicode_CompareWithASCIIString(k, s.as_ptr()) == 0;
            if eq(c"out") {
                out_o = v;
            } else if eq(c"dtype") {
                dtype_o = v;
            } else if eq(c"order") {
                order_o = v;
            } else if eq(c"casting") {
                casting_o = v;
            } else if eq(c"optimize") {
                opt_o = v;
            } else {
                return None;
            }
        }
        out_o = none_is_null(out_o);
        let opt = parse_optimize(opt_o, EinsumOptimize::None)?;
        let casting = parse_casting(casting_o, Casting::Safe)?;
        let order = if order_o.is_null() || is_text(order_o, &[c"K", c"k"]) {
            b'K'
        } else if is_text(order_o, &[c"A", c"a"]) {
            b'A'
        } else if is_text(order_o, &[c"C", c"c"]) {
            b'C'
        } else if is_text(order_o, &[c"F", c"f"]) {
            b'F'
        } else {
            return None;
        };

        let (spec, mut ops) = parse_einsum_args(py, t, args)?;
        let n_out = spec.output.len();
        if n_out > MAX_NDIM {
            return None;
        }
        // The output axes as they lie in memory, outermost first.
        let axes: Vec<usize> = match order {
            b'K' => keep_order(&spec, &ops),
            b'C' => (0..n_out).collect(),
            b'A' if !ops.iter().all(f_contiguous) => (0..n_out).collect(),
            _ => (0..n_out).rev().collect(),
        };
        let (common_kind, common_type) = common(Op::Multiply, &ops)?;
        let (target_kind, target_type) = if !none_is_null(dtype_o).is_null() {
            let (tk, tt) = parse_dtype(py, dtype_o, (common_kind, common_type))?;
            if !can_cast(common_kind, tk, casting) {
                return None;
            }
            (tk, tt)
        } else if !out_o.is_null() {
            let out_op = check_out_target(t, out_o)?;
            if !can_cast(common_kind, out_op.kind, casting) {
                return None;
            }
            (out_op.kind, out_op.type_num)
        } else {
            (common_kind, common_type)
        };

        for op in &mut ops {
            op.settle(target_kind)?;
            op.convert(target_kind);
        }

        let work: usize = spec.dim_sizes.iter().product();
        let scalar_if_0d = out_o.is_null();
        let mut res: Option<Output> = None;
        let errors = watched(py, target_kind, work, || {
            with_type!(target_kind, T => {
                let mut views = Vec::with_capacity(ops.len());
                for op in &ops {
                    if let Some(v) = view_of::<T>(op) {
                        views.push(v);
                    } else {
                        return;
                    }
                }
                res = numers::einsum(&spec, &views, opt)
                    .ok()
                    .map(|arr| to_py_laid(py, t, target_type, arr, scalar_if_0d, &axes));
            });
        });
        let obj = finish_watched(errors, res)?;
        if out_o.is_null() {
            Some(obj)
        } else {
            copy_into_out(py, t, out_o, obj)
        }
    }
}

/// `numpy.einsum_path(*operands, optimize='greedy', einsum_call=False)`
pub unsafe fn einsum_path(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe {
        if t.native {
            return by_core(py, t, "einsum_path", args, named);
        }
        let mut opt_o = null_mut();
        let mut call_o = null_mut();
        for &(k, v) in named {
            let eq = |s: &CStr| ffi::PyUnicode_CompareWithASCIIString(k, s.as_ptr()) == 0;
            if eq(c"optimize") {
                opt_o = v;
            } else if eq(c"einsum_call") {
                call_o = v;
            } else {
                return None;
            }
        }
        if flag(none_is_null(call_o))? {
            return None;
        }
        let opt = parse_optimize(opt_o, EinsumOptimize::Greedy)?;
        let (spec, _ops) = parse_einsum_args(py, t, args)?;
        let path = numers::einsum_path(&spec, opt);

        let made = (|| -> PyResult<*mut PyObject> {
            let list = PyList::empty(py);
            list.append(PyString::new(py, "einsum_path"))?;
            for step in &path.steps {
                let tup = PyTuple::new(py, step.iter().copied())?;
                list.append(tup)?;
            }
            let report = PyString::new(py, &path.report);
            Ok(PyTuple::new(py, [list.into_any(), report.into_any()])?.into_ptr())
        })();
        match made {
            Ok(p) => Some(p),
            Err(e) => {
                e.restore(py);
                Some(null_mut())
            }
        }
    }
}

// =========================================================================
// `numpy.linalg` functions (17)
// =========================================================================

unsafe fn parse_matrix_norm_ord(ord_o: *mut PyObject) -> Option<MatrixNormOrd> {
    unsafe {
        if none_is_null(ord_o).is_null() || is_text(ord_o, &[c"fro"]) {
            return Some(MatrixNormOrd::Fro);
        }
        if is_text(ord_o, &[c"nuc"]) {
            return Some(MatrixNormOrd::Nuc);
        }
        let v = if ffi::PyLong_CheckExact(ord_o) != 0 {
            integer(ord_o)? as f64
        } else if ffi::PyFloat_CheckExact(ord_o) != 0 {
            ffi::PyFloat_AsDouble(ord_o)
        } else {
            return None;
        };
        match v {
            1.0 => Some(MatrixNormOrd::P1),
            -1.0 => Some(MatrixNormOrd::Neg1),
            2.0 => Some(MatrixNormOrd::P2),
            -2.0 => Some(MatrixNormOrd::Neg2),
            x if x == f64::INFINITY => Some(MatrixNormOrd::Inf),
            x if x == f64::NEG_INFINITY => Some(MatrixNormOrd::NegInf),
            _ => None,
        }
    }
}

/// `numpy.linalg.cond(x, p=None)`
pub unsafe fn cond(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        if t.native {
            return by_core(py, t, "cond", args, named);
        }
        let [x_o, p_o] = arguments([c"x", c"p"], 2, args, named)?;
        if x_o.is_null() {
            return None;
        }
        let p = if none_is_null(p_o).is_null() {
            None
        } else {
            Some(parse_matrix_norm_ord(p_o)?)
        };
        let mut x = array(t, x_o)?;
        let out_kind = float_kind(&[&x]);
        let arr = load_f64(&mut x, 2)?;
        let work = arr.as_slice().len() * arr.shape()[arr.shape().len() - 1];
        let out = run_f64(py, work, || numers::cond(&arr, p))?;
        give_f64(py, t, out_kind, out, true, true)
    }
}

/// `numpy.linalg.cross(x1, x2, /, *, axis=-1)`
pub unsafe fn cross(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        if t.native {
            return by_core(py, t, "linalg.cross", args, named);
        }
        let [axis_o] = kw_only(2, [c"axis"], args, named)?;
        let axis = if axis_o.is_null() {
            -1
        } else {
            integer(axis_o)?
        };
        let mut ops = [Operand::new(py, t, args[0])?, Operand::new(py, t, args[1])?];
        if ops[0].ndim == 0 || ops[1].ndim == 0 {
            return None;
        }
        let (kind, type_num) = common(Op::Multiply, &ops)?;
        if kind == Kind::Bool {
            return None;
        }
        let ax_a = position(axis, ops[0].ndim)?;
        let ax_b = position(axis, ops[1].ndim)?;
        if ops[0].shape[ax_a] != 3 || ops[1].shape[ax_b] != 3 {
            return None;
        }
        for op in &mut ops {
            op.settle(kind)?;
            op.convert(kind);
        }
        let [a, b] = &ops;
        let move_last = |op: &Operand, ax: usize| -> (Vec<usize>, Vec<isize>) {
            let mut sh = Vec::with_capacity(op.ndim);
            let mut st = Vec::with_capacity(op.ndim);
            let sz = kind.size() as isize;
            for i in 0..op.ndim {
                if i != ax {
                    sh.push(op.shape[i]);
                    st.push(op.strides[i] / sz);
                }
            }
            sh.push(op.shape[ax]);
            st.push(op.strides[ax] / sz);
            (sh, st)
        };
        let (sa_sh, sa_st) = move_last(a, ax_a);
        let (sb_sh, sb_st) = move_last(b, ax_b);
        let (shape_buf, ndim) = broadcast_shape(&sa_sh, &sb_sh).ok()?;
        let moved_shape = &shape_buf[..ndim];

        // Broadcast strides in `moved_shape` order, then move the last axis back to `out_ax`.
        let bcast_a = numers::raw::broadcast_strides(&sa_sh, &sa_st, moved_shape).ok()?;
        let bcast_b = numers::raw::broadcast_strides(&sb_sh, &sb_st, moved_shape).ok()?;
        let out_ax = position(axis, ndim)?;
        let mut final_shape = moved_shape[..ndim - 1].to_vec();
        final_shape.insert(out_ax, 3);

        let new = new_array(py, t, type_num, &final_shape, 0);
        if new.is_null() {
            return Some(new);
        }
        let out_ptr = crate::array::of(new).data;
        let mut so = [0isize; MAX_NDIM];
        let mut step = 1isize;
        for i in (0..ndim).rev() {
            so[i] = step;
            step *= final_shape[i] as isize;
        }
        // Stride order matching `moved_shape` (`[batch..., 3]`):
        let mut so_moved = Vec::with_capacity(ndim);
        for (i, &s) in so.iter().enumerate().take(ndim) {
            if i != out_ax {
                so_moved.push(s);
            }
        }
        so_moved.push(so[out_ax]);

        let work: usize = moved_shape.iter().product();
        macro_rules! run {
            ($($k:ident $ty:ty,)*) => {
                match kind {
                    $(Kind::$k => cross_raw::<$ty>(
                        &moved_shape[..ndim - 1],
                        (a.data().cast(), &bcast_a[..ndim]),
                        (b.data().cast(), &bcast_b[..ndim]),
                        (out_ptr.cast(), &so_moved),
                    ),)*
                    Kind::Bool => {}
                }
            };
        }
        let errors = watched(
            py,
            kind,
            work,
            || run!(I8 i8, I16 i16, I32 i32, I64 i64, U8 u8, U16 u16, U32 u32, U64 u64, F32 f32, F64 f64,),
        );
        if errors != 0 {
            ffi::Py_DECREF(new);
            return None;
        }
        Some(new)
    }
}

/// `numpy.linalg.diagonal(x, /, *, offset=0)`
pub unsafe fn diagonal(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        if t.native {
            return by_core(py, t, "linalg.diagonal", args, named);
        }
        let [offset] = kw_only(1, [c"offset"], args, named)?;
        diagonal_impl(py, t, args[0], offset, null_mut(), null_mut(), [-2, -1])
    }
}

/// `numpy.linalg.eig(a)`
pub unsafe fn eig(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        if t.native {
            return by_core(py, t, "eig", args, named);
        }
        let [a_o] = arguments([c"a"], 1, args, named)?;
        let mut a = array(t, a_o)?;
        let out_kind = float_kind(&[&a]);
        let arr = load_f64(&mut a, 2)?;
        let work = arr.as_slice().len() * arr.shape()[arr.shape().len() - 1];
        let res = run_f64(py, work, || numers::eig(&arr))?;
        let vals = give_complex(py, t, out_kind, res.values_re, res.values_im)?;
        let Some(vecs) = give_complex(py, t, out_kind, res.vectors_re, res.vectors_im) else {
            ffi::Py_DECREF(vals);
            return None;
        };
        Some(linalg_tuple(py, Some("EigResult"), &[vals, vecs]))
    }
}

/// `numpy.linalg.eigvals(a)`
pub unsafe fn eigvals(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        if t.native {
            return by_core(py, t, "eigvals", args, named);
        }
        let [a_o] = arguments([c"a"], 1, args, named)?;
        let mut a = array(t, a_o)?;
        let out_kind = float_kind(&[&a]);
        let arr = load_f64(&mut a, 2)?;
        let work = arr.as_slice().len() * arr.shape()[arr.shape().len() - 1];
        let res = run_f64(py, work, || numers::eigvals(&arr))?;
        give_complex(py, t, out_kind, res.re, res.im)
    }
}

/// `numpy.linalg.matmul(x1, x2, /)`
pub unsafe fn matmul(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    if args.len() != 2 || !named.is_empty() {
        return None;
    }
    unsafe { product(py, t, Product::Matmul, args) }
}

/// `numpy.linalg.matrix_norm(x, /, *, keepdims=False, ord='fro')`
pub unsafe fn matrix_norm(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe {
        if t.native {
            return by_core(py, t, "matrix_norm", args, named);
        }
        let [keepdims_o, ord_o] = kw_only(1, [c"keepdims", c"ord"], args, named)?;
        let keepdims = flag(none_is_null(keepdims_o))?;
        let ord = parse_matrix_norm_ord(ord_o)?;
        let mut x = array(t, args[0])?;
        let out_kind = float_kind(&[&x]);
        let arr = load_f64(&mut x, 2)?;
        let work = arr.as_slice().len();
        let mut out = run_f64(py, work, || numers::matrix_norm(&arr, ord))?;
        if keepdims {
            let mut sh = out.shape().to_vec();
            sh.extend([1, 1]);
            out = out.reshape(&sh).ok()?;
        }
        give_f64(py, t, out_kind, out, !keepdims, false)
    }
}

/// `numpy.linalg.matrix_power(a, n)`
pub unsafe fn matrix_power(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe {
        if t.native {
            return by_core(py, t, "matrix_power", args, named);
        }
        let [a_o, n_o] = arguments([c"a", c"n"], 2, args, named)?;
        if a_o.is_null() || n_o.is_null() {
            return None;
        }
        let n = integer(n_o)?;
        let mut a = array(t, a_o)?;
        let nd = a.ndim;
        if nd < 2 || a.shape[nd - 2] != a.shape[nd - 1] {
            return None;
        }
        if n < 0 {
            let out_kind = float_kind(&[&a]);
            let arr = load_f64(&mut a, 2)?;
            let work = arr.as_slice().len() * arr.shape()[nd - 1];
            let res = run_f64(py, work, || numers::matrix_power_neg(&arr, n))?;
            return give_f64(py, t, out_kind, res, false, false);
        }
        let kind = a.kind;
        let type_num = a.type_num;
        let work = a.shape().iter().product::<usize>() * a.shape[nd - 1];
        let mut res: Option<Output> = None;
        let errors = watched(py, kind, work, || {
            with_type!(kind, T => {
                if let Some(va) = view_of::<T>(&a) {
                    res = numers::matrix_power(&va, n as u64)
                        .ok()
                        .map(|arr| to_py(py, t, type_num, arr, false, 0));
                }
            });
        });
        finish_watched(errors, res)
    }
}

/// `numpy.linalg.matrix_transpose(x, /)`
pub unsafe fn matrix_transpose(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    if t.native {
        return unsafe { by_core(py, t, "linalg.matrix_transpose", args, named) };
    }
    if args.len() != 1 || !named.is_empty() {
        return None;
    }
    unsafe { top_matrix_transpose(py, t, args, &[]) }
}

/// `numpy.linalg.multi_dot(arrays, *, out=None)`
pub unsafe fn multi_dot(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe {
        if t.native {
            return by_core(py, t, "multi_dot", args, named);
        }
        let [arrays_o, out_o] = arguments([c"arrays", c"out"], 1, args, named)?;
        if arrays_o.is_null() {
            return None;
        }
        if ffi::PyList_CheckExact(arrays_o) == 0 && ffi::PyTuple_CheckExact(arrays_o) == 0 {
            return None;
        }
        let elems = items(arrays_o)?;
        if elems.len() < 2 {
            return None;
        }
        let mut ops = Vec::with_capacity(elems.len());
        for obj in elems {
            let op = Operand::new(py, t, obj)?;
            if op.ndim == 0 || op.ndim > 2 {
                return None;
            }
            ops.push(op);
        }
        let (kind, type_num) = common(Op::Multiply, &ops)?;
        for op in &mut ops {
            op.settle(kind)?;
            op.convert(kind);
        }
        let out_o = none_is_null(out_o);
        let scalar_if_0d = out_o.is_null();
        let work: usize = ops
            .iter()
            .map(|o| o.shape().iter().product::<usize>())
            .sum();
        let mut res: Option<Output> = None;
        let errors = watched(py, kind, work, || {
            with_type!(kind, T => {
                let mut views = Vec::with_capacity(ops.len());
                for op in &ops {
                    if let Some(v) = view_of::<T>(op) {
                        views.push(v);
                    } else {
                        return;
                    }
                }
                res = numers::multi_dot(&views)
                    .ok()
                    .map(|arr| to_py(py, t, type_num, arr, scalar_if_0d, 0));
            });
        });
        let obj = finish_watched(errors, res)?;
        if out_o.is_null() {
            Some(obj)
        } else {
            copy_into_out(py, t, out_o, obj)
        }
    }
}

/// `numpy.linalg.outer(x1, x2, /)`
pub unsafe fn outer(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    if args.len() != 2 || !named.is_empty() {
        return None;
    }
    unsafe { linalg_outer_impl(py, t, args) }
}

/// `numpy.linalg.tensordot(x1, x2, /, *, axes=2)`
pub unsafe fn linalg_tensordot(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe {
        if t.native {
            return by_core(py, t, "linalg.tensordot", args, named);
        }
        let [axes] = kw_only(2, [c"axes"], args, named)?;
        tensordot_impl(py, t, args[0], args[1], axes)
    }
}

/// `numpy.linalg.tensorinv(a, ind=2)`
pub unsafe fn tensorinv(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe {
        if t.native {
            return by_core(py, t, "tensorinv", args, named);
        }
        let [a_o, ind_o] = arguments([c"a", c"ind"], 2, args, named)?;
        if a_o.is_null() {
            return None;
        }
        let ind = if ind_o.is_null() {
            2
        } else {
            usize::try_from(integer(ind_o)?).ok()?
        };
        let mut a = Operand::new(py, t, a_o)?;
        if ind == 0 || ind > a.ndim || a.shape().contains(&0) {
            return None;
        }
        let out_kind = float_kind(&[&a]);
        let arr = load_f64(&mut a, 1)?;
        let n: usize = arr.shape()[..ind].iter().product();
        let res = run_f64(py, n.saturating_pow(3), || numers::tensorinv(&arr, ind))?;
        give_f64(py, t, out_kind, res, false, false)
    }
}

/// `numpy.linalg.tensorsolve(a, b, axes=None)`
pub unsafe fn tensorsolve(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe {
        if t.native {
            return by_core(py, t, "tensorsolve", args, named);
        }
        let [a_o, b_o, axes_o] = arguments([c"a", c"b", c"axes"], 3, args, named)?;
        if a_o.is_null() || b_o.is_null() {
            return None;
        }
        let axes = if none_is_null(axes_o).is_null() {
            None
        } else if ffi::PyLong_CheckExact(axes_o) != 0 {
            Some(vec![integer(axes_o)? as isize])
        } else if ffi::PyList_CheckExact(axes_o) != 0 || ffi::PyTuple_CheckExact(axes_o) != 0 {
            Some(
                integers(axes_o)?
                    .into_iter()
                    .map(|v| v as isize)
                    .collect::<Vec<_>>(),
            )
        } else {
            return None;
        };
        let mut a = Operand::new(py, t, a_o)?;
        let mut b = Operand::new(py, t, b_o)?;
        if a.shape().contains(&0) || b.shape().contains(&0) {
            return None;
        }
        let out_kind = float_kind(&[&a, &b]);
        let (a_arr, b_arr) = (load_f64(&mut a, 1)?, load_f64(&mut b, 0)?);
        let n: usize = b_arr.shape().iter().product();
        let res = run_f64(py, n.saturating_pow(3), || {
            numers::tensorsolve(&a_arr, &b_arr, axes.as_deref())
        })?;
        give_f64(py, t, out_kind, res, false, false)
    }
}

/// `numpy.linalg.trace(x, /, *, offset=0, dtype=None)`
pub unsafe fn trace(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        if t.native {
            return by_core(py, t, "linalg.trace", args, named);
        }
        let [offset, dtype] = kw_only(1, [c"offset", c"dtype"], args, named)?;
        trace_impl(
            py,
            t,
            args[0],
            offset,
            null_mut(),
            null_mut(),
            dtype,
            null_mut(),
            -2,
            -1,
        )
    }
}

/// `numpy.linalg.vecdot(x1, x2, /, *, axis=-1)`
pub unsafe fn linalg_vecdot(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe {
        let [axis] = kw_only(2, [c"axis"], args, named)?;
        vecdot_impl(py, t, args[0], args[1], axis, null_mut())
    }
}

/// `numpy.linalg.vector_norm(x, /, *, axis=None, keepdims=False, ord=2)`
pub unsafe fn vector_norm(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe {
        if t.native {
            return by_core(py, t, "vector_norm", args, named);
        }
        let [axis_o, keepdims_o, ord_o] = kw_only(1, [c"axis", c"keepdims", c"ord"], args, named)?;
        let keepdims = flag(none_is_null(keepdims_o))?;
        let ord = if none_is_null(ord_o).is_null() {
            2.0
        } else if ffi::PyLong_CheckExact(ord_o) != 0 {
            integer(ord_o)? as f64
        } else if ffi::PyFloat_CheckExact(ord_o) != 0 {
            ffi::PyFloat_AsDouble(ord_o)
        } else {
            return None;
        };
        if ord.is_nan() {
            return None;
        }
        let mut x = Operand::new(py, t, args[0])?;
        let ndim = x.ndim;
        let axis_o = none_is_null(axis_o);
        let axes: Vec<usize> = if axis_o.is_null() {
            (0..ndim).collect()
        } else if ffi::PyLong_CheckExact(axis_o) != 0 {
            vec![position(integer(axis_o)?, ndim)?]
        } else if ffi::PyTuple_CheckExact(axis_o) != 0 {
            let n = ffi::PyTuple_Size(axis_o);
            let mut v = Vec::with_capacity(n as usize);
            for i in 0..n {
                v.push(position(integer(ffi::PyTuple_GetItem(axis_o, i))?, ndim)?);
            }
            v
        } else {
            return None;
        };

        let out_kind = float_kind(&[&x]);
        let arr = load_f64(&mut x, 0)?;
        let work = arr.as_slice().len();
        let mut out = run_f64(py, work, || numers::vector_norm(&arr, &axes, ord))?;
        if keepdims {
            let mut kshape = vec![0usize; ndim];
            let mut reduced = vec![false; ndim];
            for &ax in &axes {
                reduced[ax] = true;
            }
            let mut j = 0;
            for i in 0..ndim {
                if reduced[i] {
                    kshape[i] = 1;
                } else {
                    kshape[i] = out.shape()[j];
                    j += 1;
                }
            }
            out = out.reshape(&kshape).ok()?;
        }
        give_f64(py, t, out_kind, out, !keepdims, false)
    }
}
