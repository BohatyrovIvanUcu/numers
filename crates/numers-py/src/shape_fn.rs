//! Shape manipulation, views, joining, splitting, and queries (`reshape`, `ravel`, `flatten`,
//! `transpose`, `permute_dims`, `matrix_transpose`, `swapaxes`, `moveaxis`, `rollaxis`, `squeeze`,
//! `expand_dims`, `atleast_*d`, `broadcast_*`, `concatenate`/`concat`, `stack`, `vstack`,
//! `hstack`, `dstack`, `column_stack`, `block`, `*split`, `unstack`, `flip*`, `rot90`, `roll`,
//! `repeat`, `tile`, `ndim`, `shape`, `size`).

use std::ffi::{c_int, c_long};
use std::ptr::null_mut;

use numers::raw::{
    broadcast_strides, copy_strided_c, copy_strided_f, copy_strided_to, repeat_raw, roll_raw,
    tile_raw,
};
use numers::shape_dyn;
use numers::{DynArray, MAX_NDIM, Order, broadcast_shapes};
use numpy::npyffi::{
    NPY_ARRAY_ALIGNED, NPY_ARRAY_F_CONTIGUOUS, NPY_ARRAY_WRITEABLE, PY_ARRAY_API, npy_intp,
};
use pyo3::ffi::{self, PyObject};
use pyo3::prelude::*;

use crate::array::{Types, fields};
use crate::bridge::{dyn_array, operand, to_python, type_num};
use crate::function::{Named, arguments};
use crate::operand::{Operand, Weight, common_number};
use crate::reduce::{flag, integer};
use crate::sort::{array, none_is_null, position, target, tuple};
use crate::ufunc::{DETACH_FROM, new_array};

type Output = Option<*mut PyObject>;

pub(crate) type RawInfo = (
    *mut PyObject,
    *mut u8,
    c_int,
    usize,
    bool,
    Vec<usize>,
    Vec<isize>,
);

/// Creates a zero-copy view `Array` (or `ndarray` if 0-D) sharing memory with `base`.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn view_from(
    py: Python<'_>,
    t: &Types,
    base: *mut PyObject,
    type_num: c_int,
    shape: &[usize],
    strides_bytes: &[isize],
    data: *mut u8,
    writeable: bool,
) -> Output {
    if shape.len() > MAX_NDIM {
        return None;
    }
    unsafe {
        let subtype = if shape.is_empty() { t.ndarray } else { t.array };
        let descr = PY_ARRAY_API.PyArray_DescrFromType(py, type_num);
        if descr.is_null() {
            return Some(null_mut());
        }
        let mut flags = NPY_ARRAY_ALIGNED;
        if writeable {
            flags |= NPY_ARRAY_WRITEABLE;
        }
        let arr = PY_ARRAY_API.PyArray_NewFromDescr(
            py,
            subtype,
            descr, // stolen
            shape.len() as c_int,
            shape.as_ptr() as *mut npy_intp,
            strides_bytes.as_ptr() as *mut npy_intp,
            data.cast(),
            flags,
            null_mut(),
        );
        if arr.is_null() {
            return Some(null_mut());
        }
        ffi::Py_INCREF(base);
        if PY_ARRAY_API.PyArray_SetBaseObject(py, arr.cast(), base) < 0 {
            ffi::Py_DECREF(arr);
            return Some(null_mut());
        }
        Some(arr)
    }
}

/// Returns `(base_ptr, data_ptr, type_num, elem_size, writeable, shape, strides_bytes)` for `obj`.
pub(crate) unsafe fn raw_info(t: &Types, obj: *mut PyObject) -> Option<RawInfo> {
    unsafe {
        let f = fields(t, obj)?;
        let op = Operand::from_array(f)?;
        let writeable = f.flags & NPY_ARRAY_WRITEABLE != 0;
        let shape = op.shape().to_vec();
        let strides = op.strides[..op.ndim].to_vec();
        Some((
            obj,
            f.data.cast(),
            op.type_num,
            op.kind.size(),
            writeable,
            shape,
            strides,
        ))
    }
}

pub(crate) unsafe fn parse_order_cf(obj: *mut PyObject) -> Option<bool> {
    unsafe {
        if obj.is_null() {
            return Some(false);
        }
        if ffi::PyUnicode_CheckExact(obj) == 0 {
            return None;
        }
        if ffi::PyUnicode_CompareWithASCIIString(obj, c"C".as_ptr()) == 0
            || ffi::PyUnicode_CompareWithASCIIString(obj, c"c".as_ptr()) == 0
        {
            Some(false)
        } else if ffi::PyUnicode_CompareWithASCIIString(obj, c"F".as_ptr()) == 0
            || ffi::PyUnicode_CompareWithASCIIString(obj, c"f".as_ptr()) == 0
        {
            Some(true)
        } else {
            None
        }
    }
}

/// Extracts a core [`DynArray`] and its NumPy type number when the type is non-opaque.
unsafe fn dyn_operand(py: Python<'_>, obj: *mut PyObject) -> Option<(DynArray, c_int)> {
    if obj.is_null() {
        return None;
    }
    let (a, num) = unsafe { operand(Borrowed::from_ptr(py, obj).as_any())? };
    type_num(a.dtype())?;
    Some((a, num))
}

/// Converts `res` to a Python `NativeArray` while keeping `_keep` alive so `Arc::strong_count`
/// accurately distinguishes views (`OWNDATA=False`) from fresh allocations (`OWNDATA=True`).
unsafe fn to_py_keep(py: Python<'_>, res: DynArray, num: c_int, _keep: DynArray) -> *mut PyObject {
    let out = to_python(py, res, Some(num), false).map_or_else(
        |e| {
            e.restore(py);
            null_mut()
        },
        Bound::into_ptr,
    );
    drop(_keep);
    out
}

unsafe fn parse_order_dyn(obj: *mut PyObject) -> Option<Order> {
    unsafe { parse_order_cf(obj) }.map(|f| if f { Order::F } else { Order::C })
}

unsafe fn parse_isize_seq(obj: *mut PyObject) -> Option<Vec<isize>> {
    unsafe {
        if ffi::PyLong_CheckExact(obj) != 0 {
            return Some(vec![integer(obj)? as isize]);
        }
        let items = extract_seq(obj)?;
        let mut out = Vec::with_capacity(items.len());
        for item in items {
            out.push(integer(item)? as isize);
        }
        Some(out)
    }
}

fn c_strides(shape: &[usize], elem_size: usize) -> Vec<isize> {
    let mut s = vec![0isize; shape.len()];
    let mut step = elem_size as isize;
    for i in (0..shape.len()).rev() {
        s[i] = step;
        step *= shape[i] as isize;
    }
    s
}

fn f_strides(shape: &[usize], elem_size: usize) -> Vec<isize> {
    let mut s = vec![0isize; shape.len()];
    let mut step = elem_size as isize;
    for i in 0..shape.len() {
        s[i] = step;
        step *= shape[i] as isize;
    }
    s
}

/// Attempts zero-copy stride computation for reshaping `old_shape`/`old_strides` into `new_shape`.
fn view_reshape_strides(
    old_shape: &[usize],
    old_strides: &[isize],
    elem_size: usize,
    new_shape: &[usize],
    f_order: bool,
) -> Option<Vec<isize>> {
    let total: usize = old_shape.iter().product();
    if total == 0 {
        return Some(if f_order {
            f_strides(new_shape, elem_size)
        } else {
            c_strides(new_shape, elem_size)
        });
    }
    // Check if `old_shape` is contiguous in target order (`C` or `F`) with unit element stride.
    let mut expected = elem_size as isize;
    let is_contig = if f_order {
        (0..old_shape.len()).all(|i| {
            let ok = old_shape[i] == 1 || old_strides[i] == expected;
            expected *= old_shape[i] as isize;
            ok
        })
    } else {
        (0..old_shape.len()).rev().all(|i| {
            let ok = old_shape[i] == 1 || old_strides[i] == expected;
            expected *= old_shape[i] as isize;
            ok
        })
    };
    if is_contig {
        return Some(if f_order {
            f_strides(new_shape, elem_size)
        } else {
            c_strides(new_shape, elem_size)
        });
    }
    // Compress contiguous chunks in `old_shape` and check if `new_shape` factors cleanly.
    let mut chunks: Vec<(usize, isize)> = Vec::new();
    let order: Box<dyn Iterator<Item = usize>> = if f_order {
        Box::new(0..old_shape.len())
    } else {
        Box::new((0..old_shape.len()).rev())
    };
    for i in order {
        let d = old_shape[i];
        if d == 1 {
            continue;
        }
        let st = old_strides[i];
        if let Some(last) = chunks.last_mut()
            && st == last.1 * last.0 as isize
        {
            last.0 *= d;
        } else {
            chunks.push((d, st));
        }
    }
    let mut out = vec![0isize; new_shape.len()];
    let mut chunk_idx = 0usize;
    let mut rem = chunks.first().map_or(1, |c| c.0);
    let mut stride = chunks.first().map_or(elem_size as isize, |c| c.1);
    let new_order: Vec<usize> = if f_order {
        (0..new_shape.len()).collect()
    } else {
        (0..new_shape.len()).rev().collect()
    };
    for i in new_order {
        let d = new_shape[i];
        if d == 1 {
            out[i] = stride;
            continue;
        }
        if rem == 1 {
            chunk_idx += 1;
            if chunk_idx >= chunks.len() {
                return None;
            }
            rem = chunks[chunk_idx].0;
            stride = chunks[chunk_idx].1;
        }
        if !rem.is_multiple_of(d) {
            return None;
        }
        out[i] = stride;
        stride *= d as isize;
        rem /= d;
    }
    Some(out)
}

unsafe fn resolve_new_shape(obj: *mut PyObject, total: usize) -> Option<Vec<usize>> {
    unsafe {
        let mut raw = Vec::new();
        if ffi::PyLong_CheckExact(obj) != 0 {
            raw.push(integer(obj)?);
        } else {
            let is_tup = ffi::PyTuple_CheckExact(obj) != 0;
            let is_lst = ffi::PyList_CheckExact(obj) != 0;
            if !is_tup && !is_lst {
                return None;
            }
            let n = if is_tup {
                ffi::PyTuple_Size(obj)
            } else {
                ffi::PyList_Size(obj)
            } as usize;
            if n > MAX_NDIM {
                return None;
            }
            for i in 0..n {
                let item = if is_tup {
                    ffi::PyTuple_GetItem(obj, i as isize)
                } else {
                    ffi::PyList_GetItem(obj, i as isize)
                };
                raw.push(integer(item)?);
            }
        }
        resolve_dim_list(&raw, total)
    }
}

fn resolve_dim_list(raw: &[i64], total: usize) -> Option<Vec<usize>> {
    if raw.len() > MAX_NDIM {
        return None;
    }
    let mut neg_idx = None;
    let mut known = 1usize;
    let mut out = vec![0usize; raw.len()];
    for (i, &d) in raw.iter().enumerate() {
        if d < 0 {
            if d != -1 || neg_idx.is_some() {
                return None;
            }
            neg_idx = Some(i);
        } else {
            let du = d as usize;
            known = known.checked_mul(du)?;
            out[i] = du;
        }
    }
    if let Some(idx) = neg_idx {
        if known == 0 || !total.is_multiple_of(known) {
            return None;
        }
        out[idx] = total / known;
    } else if known != total {
        return None;
    }
    Some(out)
}

unsafe fn reshape_core(
    py: Python<'_>,
    t: &Types,
    a_obj: *mut PyObject,
    new_shape: Vec<usize>,
    f_order: bool,
    copy_opt: Option<bool>,
) -> Output {
    unsafe {
        if new_shape.is_empty() {
            return None; // 0-d result stays plain ndarray
        }
        let (base, data, type_num, elem_size, writeable, old_shape, old_strides) =
            raw_info(t, a_obj)?;
        if copy_opt != Some(true)
            && let Some(new_strides) =
                view_reshape_strides(&old_shape, &old_strides, elem_size, &new_shape, f_order)
        {
            return view_from(
                py,
                t,
                base,
                type_num,
                &new_shape,
                &new_strides,
                data,
                writeable,
            );
        }
        if copy_opt == Some(false) {
            return None; // NumPy raises ValueError: Unable to avoid copy
        }
        let order = if f_order { NPY_ARRAY_F_CONTIGUOUS } else { 0 };
        let new = new_array(py, t, type_num, &new_shape, order);
        if new.is_null() {
            return Some(new);
        }
        let total: usize = old_shape.iter().product();
        if total > 0 {
            let dst = crate::array::of(new).data.cast::<u8>();
            let elem_strides: Vec<isize> =
                old_strides.iter().map(|s| s / elem_size as isize).collect();
            if f_order {
                copy_strided_f(&old_shape, data, &elem_strides, dst, elem_size);
            } else {
                copy_strided_c(&old_shape, data, &elem_strides, dst, elem_size);
            }
        }
        Some(new)
    }
}

pub unsafe fn reshape(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let names = [c"a", c"shape", c"order", c"copy"];
        let [a_o, shape_o, order_o, copy_o] = arguments(names, 3, args, named)?;
        if a_o.is_null() || shape_o.is_null() {
            return None;
        }
        let copy_opt = if none_is_null(copy_o).is_null() {
            None
        } else {
            Some(flag(copy_o)?)
        };
        if t.native {
            let (a, num) = dyn_operand(py, a_o)?;
            let new_shape = resolve_new_shape(shape_o, a.len())?;
            let order = parse_order_dyn(order_o)?;
            let res = shape_dyn::reshape(&a, &new_shape, order, copy_opt).ok()?;
            return Some(to_py_keep(py, res, num, a));
        }
        let a = array(t, a_o)?;
        let total: usize = a.shape().iter().product();
        let new_shape = resolve_new_shape(shape_o, total)?;
        let f_order = parse_order_cf(order_o)?;
        reshape_core(py, t, a_o, new_shape, f_order, copy_opt)
    }
}

pub unsafe fn reshape_method(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe {
        if args.len() < 2 {
            return None;
        }
        let a_o = args[0];
        let mut order_o = null_mut();
        let mut copy_o = null_mut();
        for &(k, v) in named {
            if ffi::PyUnicode_CompareWithASCIIString(k, c"order".as_ptr()) == 0 {
                order_o = v;
            } else if ffi::PyUnicode_CompareWithASCIIString(k, c"copy".as_ptr()) == 0 {
                copy_o = v;
            } else {
                return None;
            }
        }
        let copy_opt = if none_is_null(copy_o).is_null() {
            None
        } else {
            Some(flag(copy_o)?)
        };
        if t.native {
            let (a, num) = dyn_operand(py, a_o)?;
            let order = parse_order_dyn(order_o)?;
            let total = a.len();
            let new_shape = if args.len() == 2 {
                resolve_new_shape(args[1], total)?
            } else {
                let mut raw = Vec::with_capacity(args.len() - 1);
                for &item in &args[1..] {
                    raw.push(integer(item)?);
                }
                resolve_dim_list(&raw, total)?
            };
            let res = shape_dyn::reshape(&a, &new_shape, order, copy_opt).ok()?;
            return Some(to_py_keep(py, res, num, a));
        }
        let a = array(t, a_o)?;
        let total: usize = a.shape().iter().product();
        let f_order = parse_order_cf(order_o)?;
        let new_shape = if args.len() == 2 {
            resolve_new_shape(args[1], total)?
        } else {
            let mut raw = Vec::with_capacity(args.len() - 1);
            for &item in &args[1..] {
                raw.push(integer(item)?);
            }
            resolve_dim_list(&raw, total)?
        };
        reshape_core(py, t, a_o, new_shape, f_order, copy_opt)
    }
}

pub unsafe fn ravel(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let [a_o, order_o] = arguments([c"a", c"order"], 2, args, named)?;
        if a_o.is_null() {
            return None;
        }
        if t.native {
            let (a, num) = dyn_operand(py, a_o)?;
            let order = parse_order_dyn(order_o)?;
            let res = shape_dyn::ravel(&a, order).ok()?;
            return Some(to_py_keep(py, res, num, a));
        }
        let a = array(t, a_o)?;
        let total: usize = a.shape().iter().product();
        let f_order = parse_order_cf(order_o)?;
        // A view only if it is contiguous: `a[::2].ravel()` copies.
        let (_, _, _, size, _, shape, strides) = raw_info(t, a_o)?;
        let view = view_reshape_strides(&shape, &strides, size, &[total], f_order)
            .is_some_and(|s| total < 2 || s[0] == size as isize);
        reshape_core(py, t, a_o, vec![total], f_order, (!view).then_some(true))
    }
}

pub unsafe fn flatten(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let [a_o, order_o] = arguments([c"a", c"order"], 2, args, named)?;
        if a_o.is_null() {
            return None;
        }
        if t.native {
            let (a, num) = dyn_operand(py, a_o)?;
            let order = parse_order_dyn(order_o)?;
            let res = shape_dyn::flatten(&a, order).ok()?;
            return Some(to_py_keep(py, res, num, a));
        }
        let a = array(t, a_o)?;
        let total: usize = a.shape().iter().product();
        let f_order = parse_order_cf(order_o)?;
        reshape_core(py, t, a_o, vec![total], f_order, Some(true))
    }
}

unsafe fn transpose_core(
    py: Python<'_>,
    t: &Types,
    a_o: *mut PyObject,
    axes_list: Option<Vec<usize>>,
) -> Output {
    unsafe {
        let (base, data, type_num, _, writeable, old_shape, old_strides) = raw_info(t, a_o)?;
        let ndim = old_shape.len();
        if ndim == 0 {
            return None;
        }
        let perm: Vec<usize> = match axes_list {
            Some(ax) => ax,
            None => (0..ndim).rev().collect(),
        };
        if perm.len() != ndim {
            return None;
        }
        let mut seen = [false; MAX_NDIM];
        let mut ns = Vec::with_capacity(ndim);
        let mut nst = Vec::with_capacity(ndim);
        for &ax in &perm {
            if ax >= ndim || std::mem::replace(&mut seen[ax], true) {
                return None;
            }
            ns.push(old_shape[ax]);
            nst.push(old_strides[ax]);
        }
        view_from(py, t, base, type_num, &ns, &nst, data, writeable)
    }
}

unsafe fn parse_axes_seq(obj: *mut PyObject, ndim: usize) -> Option<Vec<usize>> {
    unsafe {
        let is_tup = ffi::PyTuple_CheckExact(obj) != 0;
        let is_lst = ffi::PyList_CheckExact(obj) != 0;
        if !is_tup && !is_lst {
            return None;
        }
        let n = if is_tup {
            ffi::PyTuple_Size(obj)
        } else {
            ffi::PyList_Size(obj)
        } as usize;
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let item = if is_tup {
                ffi::PyTuple_GetItem(obj, i as isize)
            } else {
                ffi::PyList_GetItem(obj, i as isize)
            };
            out.push(position(integer(item)?, ndim)?);
        }
        Some(out)
    }
}

pub unsafe fn transpose(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe {
        let [a_o, axes_o] = arguments([c"a", c"axes"], 2, args, named)?;
        if a_o.is_null() {
            return None;
        }
        if t.native {
            let (a, num) = dyn_operand(py, a_o)?;
            let axes = if none_is_null(axes_o).is_null() {
                None
            } else {
                Some(parse_axes_seq(axes_o, a.ndim())?)
            };
            let res = shape_dyn::transpose(&a, axes.as_deref()).ok()?;
            return Some(to_py_keep(py, res, num, a));
        }
        let a = array(t, a_o)?;
        let axes = if none_is_null(axes_o).is_null() {
            None
        } else {
            Some(parse_axes_seq(axes_o, a.ndim)?)
        };
        transpose_core(py, t, a_o, axes)
    }
}

pub unsafe fn transpose_method(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe {
        if args.is_empty() || !named.is_empty() {
            return None;
        }
        let a_o = args[0];
        if t.native {
            let (a, num) = dyn_operand(py, a_o)?;
            let ndim = a.ndim();
            let axes = if args.len() == 1 || (args.len() == 2 && args[1] == ffi::Py_None()) {
                None
            } else if args.len() == 2 && ffi::PyLong_CheckExact(args[1]) == 0 {
                Some(parse_axes_seq(args[1], ndim)?)
            } else {
                let mut out = Vec::with_capacity(args.len() - 1);
                for &item in &args[1..] {
                    out.push(position(integer(item)?, ndim)?);
                }
                Some(out)
            };
            let res = shape_dyn::transpose(&a, axes.as_deref()).ok()?;
            return Some(to_py_keep(py, res, num, a));
        }
        let a = array(t, a_o)?;
        let axes = if args.len() == 1 || (args.len() == 2 && args[1] == ffi::Py_None()) {
            None
        } else if args.len() == 2 && ffi::PyLong_CheckExact(args[1]) == 0 {
            Some(parse_axes_seq(args[1], a.ndim)?)
        } else {
            let mut out = Vec::with_capacity(args.len() - 1);
            for &item in &args[1..] {
                out.push(position(integer(item)?, a.ndim)?);
            }
            Some(out)
        };
        transpose_core(py, t, a_o, axes)
    }
}

pub unsafe fn permute_dims(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe { transpose(py, t, args, named) }
}

pub unsafe fn matrix_transpose(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe {
        let [x_o] = arguments([c"x"], 1, args, named)?;
        if x_o.is_null() {
            return None;
        }
        if t.native {
            let (a, num) = dyn_operand(py, x_o)?;
            let res = shape_dyn::matrix_transpose(&a).ok()?;
            return Some(to_py_keep(py, res, num, a));
        }
        let a = array(t, x_o)?;
        if a.ndim < 2 {
            return None;
        }
        let mut axes: Vec<usize> = (0..a.ndim).collect();
        axes.swap(a.ndim - 2, a.ndim - 1);
        transpose_core(py, t, x_o, Some(axes))
    }
}

pub unsafe fn swapaxes(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let [a_o, ax1_o, ax2_o] = arguments([c"a", c"axis1", c"axis2"], 3, args, named)?;
        if a_o.is_null() || ax1_o.is_null() || ax2_o.is_null() {
            return None;
        }
        if t.native {
            let (a, num) = dyn_operand(py, a_o)?;
            let res =
                shape_dyn::swapaxes(&a, integer(ax1_o)? as isize, integer(ax2_o)? as isize).ok()?;
            return Some(to_py_keep(py, res, num, a));
        }
        let a = array(t, a_o)?;
        let ax1 = position(integer(ax1_o)?, a.ndim)?;
        let ax2 = position(integer(ax2_o)?, a.ndim)?;
        let mut axes: Vec<usize> = (0..a.ndim).collect();
        axes.swap(ax1, ax2);
        transpose_core(py, t, a_o, Some(axes))
    }
}

pub unsafe fn moveaxis(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let [a_o, src_o, dst_o] = arguments([c"a", c"source", c"destination"], 3, args, named)?;
        if a_o.is_null() || src_o.is_null() || dst_o.is_null() {
            return None;
        }
        if t.native {
            let (a, num) = dyn_operand(py, a_o)?;
            let src = parse_isize_seq(src_o)?;
            let dst = parse_isize_seq(dst_o)?;
            let res = shape_dyn::moveaxis(&a, &src, &dst).ok()?;
            return Some(to_py_keep(py, res, num, a));
        }
        let a = array(t, a_o)?;
        let parse_one_or_many = |o: *mut PyObject| -> Option<Vec<usize>> {
            if ffi::PyLong_CheckExact(o) != 0 {
                Some(vec![position(integer(o)?, a.ndim)?])
            } else {
                parse_axes_seq(o, a.ndim)
            }
        };
        let src = parse_one_or_many(src_o)?;
        let dst = parse_one_or_many(dst_o)?;
        if src.len() != dst.len() {
            return None;
        }
        let mut seen_s = [false; MAX_NDIM];
        let mut seen_d = [false; MAX_NDIM];
        for (&s, &d) in src.iter().zip(&dst) {
            if std::mem::replace(&mut seen_s[s], true) || std::mem::replace(&mut seen_d[d], true) {
                return None;
            }
        }
        let order: Vec<usize> = (0..a.ndim).filter(|i| !seen_s[*i]).collect();
        let mut axes = vec![0usize; a.ndim];
        for (&s, &d) in src.iter().zip(&dst) {
            axes[d] = s;
        }
        let mut it = order.into_iter();
        for (i, slot) in axes.iter_mut().enumerate() {
            if !seen_d[i] {
                *slot = it.next().unwrap();
            }
        }
        transpose_core(py, t, a_o, Some(axes))
    }
}

pub unsafe fn rollaxis(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let [a_o, ax_o, start_o] = arguments([c"a", c"axis", c"start"], 3, args, named)?;
        if a_o.is_null() || ax_o.is_null() {
            return None;
        }
        let start = if start_o.is_null() {
            0isize
        } else {
            integer(start_o)? as isize
        };
        if t.native {
            let (a, num) = dyn_operand(py, a_o)?;
            let res = shape_dyn::rollaxis(&a, integer(ax_o)? as isize, start).ok()?;
            return Some(to_py_keep(py, res, num, a));
        }
        let a = array(t, a_o)?;
        let axis = position(integer(ax_o)?, a.ndim)?;
        let start = if start < 0 {
            (start + a.ndim as isize) as usize
        } else {
            start as usize
        };
        if start > a.ndim {
            return None;
        }
        if axis == start || axis + 1 == start {
            return transpose_core(py, t, a_o, Some((0..a.ndim).collect()));
        }
        let mut axes: Vec<usize> = (0..a.ndim).collect();
        axes.remove(axis);
        let ins = if start > axis { start - 1 } else { start };
        axes.insert(ins, axis);
        transpose_core(py, t, a_o, Some(axes))
    }
}

pub unsafe fn squeeze(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let [a_o, axis_o] = arguments([c"a", c"axis"], 2, args, named)?;
        if a_o.is_null() {
            return None;
        }
        if t.native {
            let (a, num) = dyn_operand(py, a_o)?;
            let axes = if none_is_null(axis_o).is_null() {
                None
            } else {
                Some(parse_isize_seq(axis_o)?)
            };
            let res = shape_dyn::squeeze(&a, axes.as_deref()).ok()?;
            return Some(to_py_keep(py, res, num, a));
        }
        let (base, data, type_num, _, writeable, old_shape, old_strides) = raw_info(t, a_o)?;
        let ndim = old_shape.len();
        let mut drop = [false; MAX_NDIM];
        if none_is_null(axis_o).is_null() {
            for (i, &d) in old_shape.iter().enumerate() {
                drop[i] = d == 1;
            }
        } else if ffi::PyLong_CheckExact(axis_o) != 0 {
            let ax = position(integer(axis_o)?, ndim)?;
            if old_shape[ax] != 1 {
                return None;
            }
            drop[ax] = true;
        } else {
            for ax in parse_axes_seq(axis_o, ndim)? {
                if old_shape[ax] != 1 || std::mem::replace(&mut drop[ax], true) {
                    return None;
                }
            }
        }
        let mut ns = Vec::with_capacity(ndim);
        let mut nst = Vec::with_capacity(ndim);
        for i in 0..ndim {
            if !drop[i] {
                ns.push(old_shape[i]);
                nst.push(old_strides[i]);
            }
        }
        view_from(py, t, base, type_num, &ns, &nst, data, writeable)
    }
}

pub unsafe fn expand_dims(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe {
        let [a_o, axis_o] = arguments([c"a", c"axis"], 2, args, named)?;
        if a_o.is_null() || axis_o.is_null() {
            return None;
        }
        if t.native {
            let (a, num) = dyn_operand(py, a_o)?;
            let axes = parse_isize_seq(axis_o)?;
            let res = shape_dyn::expand_dims(&a, &axes).ok()?;
            return Some(to_py_keep(py, res, num, a));
        }
        let (base, data, type_num, _, writeable, old_shape, old_strides) = raw_info(t, a_o)?;
        let axes = if ffi::PyLong_CheckExact(axis_o) != 0 {
            vec![integer(axis_o)?]
        } else {
            let is_tup = ffi::PyTuple_CheckExact(axis_o) != 0;
            let is_lst = ffi::PyList_CheckExact(axis_o) != 0;
            if !is_tup && !is_lst {
                return None;
            }
            let n = if is_tup {
                ffi::PyTuple_Size(axis_o)
            } else {
                ffi::PyList_Size(axis_o)
            } as usize;
            let mut v = Vec::with_capacity(n);
            for i in 0..n {
                let item = if is_tup {
                    ffi::PyTuple_GetItem(axis_o, i as isize)
                } else {
                    ffi::PyList_GetItem(axis_o, i as isize)
                };
                v.push(integer(item)?);
            }
            v
        };
        let out_ndim = old_shape.len() + axes.len();
        if out_ndim > MAX_NDIM {
            return None;
        }
        let mut inserted = [false; MAX_NDIM];
        for ax in axes {
            let pos = position(ax, out_ndim)?;
            if std::mem::replace(&mut inserted[pos], true) {
                return None;
            }
        }
        let mut ns = Vec::with_capacity(out_ndim);
        let mut nst = Vec::with_capacity(out_ndim);
        let mut j = 0usize;
        for &ins in &inserted[..out_ndim] {
            if ins {
                ns.push(1);
                nst.push(0);
            } else {
                ns.push(old_shape[j]);
                nst.push(old_strides[j]);
                j += 1;
            }
        }
        view_from(py, t, base, type_num, &ns, &nst, data, writeable)
    }
}

unsafe fn atleast_nd(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    target_nd: usize,
) -> Output {
    unsafe {
        if args.is_empty() {
            return None;
        }
        if t.native {
            let mut out = Vec::with_capacity(args.len());
            for &obj in args {
                let Some((a, num)) = dyn_operand(py, obj) else {
                    for p in out {
                        ffi::Py_DECREF(p);
                    }
                    return None;
                };
                if a.ndim() >= target_nd && ffi::Py_TYPE(obj) == t.native_type {
                    out.push(ffi::Py_NewRef(obj));
                    continue;
                }
                let Ok(res) = shape_dyn::atleast_nd(&a, target_nd) else {
                    for p in out {
                        ffi::Py_DECREF(p);
                    }
                    return None;
                };
                let p = to_py_keep(py, res, num, a);
                if p.is_null() {
                    for q in out {
                        ffi::Py_DECREF(q);
                    }
                    return Some(null_mut());
                }
                out.push(p);
            }
            return Some(if out.len() == 1 { out[0] } else { tuple(out) });
        }
        let mut out = Vec::with_capacity(args.len());
        for &obj in args {
            let Some((base, data, type_num, _, writeable, old_shape, old_strides)) =
                raw_info(t, obj)
            else {
                for p in out {
                    ffi::Py_DECREF(p);
                }
                return None;
            };
            if old_shape.len() >= target_nd && ffi::Py_TYPE(base) == t.array {
                ffi::Py_INCREF(base);
                out.push(base);
                continue;
            }
            let (ns, nst) = match (target_nd, old_shape.len()) {
                (1, 0) => (vec![1], vec![0]),
                (2, 0) => (vec![1, 1], vec![0, 0]),
                (2, 1) => (vec![1, old_shape[0]], vec![0, old_strides[0]]),
                (3, 0) => (vec![1, 1, 1], vec![0, 0, 0]),
                (3, 1) => (vec![1, old_shape[0], 1], vec![0, old_strides[0], 0]),
                (3, 2) => (
                    vec![old_shape[0], old_shape[1], 1],
                    vec![old_strides[0], old_strides[1], 0],
                ),
                _ => (old_shape, old_strides),
            };
            let Some(v) = view_from(py, t, base, type_num, &ns, &nst, data, writeable) else {
                for p in out {
                    ffi::Py_DECREF(p);
                }
                return None;
            };
            if v.is_null() {
                for p in out {
                    ffi::Py_DECREF(p);
                }
                return Some(null_mut());
            }
            out.push(v);
        }
        if out.len() == 1 {
            Some(out[0])
        } else {
            Some(tuple(out))
        }
    }
}

pub unsafe fn atleast_1d(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    if !named.is_empty() {
        return None;
    }
    unsafe { atleast_nd(py, t, args, 1) }
}
pub unsafe fn atleast_2d(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    if !named.is_empty() {
        return None;
    }
    unsafe { atleast_nd(py, t, args, 2) }
}
pub unsafe fn atleast_3d(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    if !named.is_empty() {
        return None;
    }
    unsafe { atleast_nd(py, t, args, 3) }
}

unsafe fn parse_plain_shape(obj: *mut PyObject) -> Option<Vec<usize>> {
    unsafe {
        if ffi::PyLong_CheckExact(obj) != 0 {
            return Some(vec![usize::try_from(integer(obj)?).ok()?]);
        }
        let is_tup = ffi::PyTuple_CheckExact(obj) != 0;
        let is_lst = ffi::PyList_CheckExact(obj) != 0;
        if !is_tup && !is_lst {
            return None;
        }
        let n = if is_tup {
            ffi::PyTuple_Size(obj)
        } else {
            ffi::PyList_Size(obj)
        } as usize;
        if n > MAX_NDIM {
            return None;
        }
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let item = if is_tup {
                ffi::PyTuple_GetItem(obj, i as isize)
            } else {
                ffi::PyList_GetItem(obj, i as isize)
            };
            out.push(usize::try_from(integer(item)?).ok()?);
        }
        Some(out)
    }
}

pub unsafe fn broadcast_to(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe {
        let [arr_o, shape_o, subok_o] = arguments([c"array", c"shape", c"subok"], 3, args, named)?;
        if arr_o.is_null() || shape_o.is_null() {
            return None;
        }
        if t.native {
            if !subok_o.is_null() {
                flag(subok_o)?;
            }
            let (a, num) = dyn_operand(py, arr_o)?;
            let shape = parse_plain_shape(shape_o)?;
            let res = shape_dyn::broadcast_to(&a, &shape).ok()?;
            return Some(to_py_keep(py, res, num, a));
        }
        if !subok_o.is_null() && !flag(subok_o)? {
            return None; // subok=False expects plain ndarray
        }
        let shape = parse_plain_shape(shape_o)?;
        if shape.is_empty() {
            return None;
        }
        let (base, data, type_num, _, _, old_shape, old_strides) = raw_info(t, arr_o)?;
        let st = broadcast_strides(&old_shape, &old_strides, &shape).ok()?;
        view_from(
            py,
            t,
            base,
            type_num,
            &shape,
            &st[..shape.len()],
            data,
            false,
        )
    }
}

pub unsafe fn broadcast_arrays(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe {
        let mut subok = false;
        for &(k, v) in named {
            if ffi::PyUnicode_CompareWithASCIIString(k, c"subok".as_ptr()) == 0 {
                subok = flag(v)?;
            } else {
                return None;
            }
        }
        if args.is_empty() {
            return None;
        }
        if t.native {
            let mut inputs = Vec::with_capacity(args.len());
            for &o in args {
                inputs.push(dyn_operand(py, o)?);
            }
            let refs: Vec<&DynArray> = inputs.iter().map(|(a, _)| a).collect();
            let views = shape_dyn::broadcast_arrays(&refs).ok()?;
            let mut out = Vec::with_capacity(views.len());
            for (v, &(_, num)) in views.into_iter().zip(&inputs) {
                match to_python(py, v, Some(num), false) {
                    Ok(obj) => out.push(obj.into_ptr()),
                    Err(e) => {
                        for p in out {
                            ffi::Py_DECREF(p);
                        }
                        e.restore(py);
                        return Some(null_mut());
                    }
                }
            }
            drop(inputs);
            return Some(tuple(out));
        }
        if !subok {
            return None;
        }
        let mut infos = Vec::with_capacity(args.len());
        let mut shapes_vec = Vec::with_capacity(args.len());
        for &o in args {
            let info = raw_info(t, o)?;
            shapes_vec.push(info.5.clone());
            infos.push(info);
        }
        let refs: Vec<&[usize]> = shapes_vec.iter().map(Vec::as_slice).collect();
        let target_shape = broadcast_shapes(&refs).ok()?;
        if target_shape.is_empty() {
            return None;
        }
        let mut out = Vec::with_capacity(infos.len());
        for (base, data, type_num, _, writeable, old_shape, old_strides) in infos {
            let Ok(st) = broadcast_strides(&old_shape, &old_strides, &target_shape) else {
                for p in out {
                    ffi::Py_DECREF(p);
                }
                return None;
            };
            let Some(v) = view_from(
                py,
                t,
                base,
                type_num,
                &target_shape,
                &st[..target_shape.len()],
                data,
                writeable,
            ) else {
                for p in out {
                    ffi::Py_DECREF(p);
                }
                return None;
            };
            if v.is_null() {
                for p in out {
                    ffi::Py_DECREF(p);
                }
                return Some(null_mut());
            }
            out.push(v);
        }
        Some(tuple(out))
    }
}

pub unsafe fn broadcast_shapes_py(
    _py: Python<'_>,
    _t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe {
        if !named.is_empty() {
            return None;
        }
        let mut shapes = Vec::with_capacity(args.len());
        for &o in args {
            shapes.push(parse_plain_shape(o)?);
        }
        let refs: Vec<&[usize]> = shapes.iter().map(Vec::as_slice).collect();
        let out = broadcast_shapes(&refs).ok()?;
        let tup = ffi::PyTuple_New(out.len() as isize);
        if tup.is_null() {
            return Some(null_mut());
        }
        for (i, d) in out.into_iter().enumerate() {
            let item = ffi::PyLong_FromSize_t(d);
            if item.is_null() {
                ffi::Py_DECREF(tup);
                return Some(null_mut());
            }
            ffi::PyTuple_SetItem(tup, i as isize, item);
        }
        Some(tup)
    }
}

unsafe fn extract_seq(seq_o: *mut PyObject) -> Option<Vec<*mut PyObject>> {
    unsafe {
        let is_tup = ffi::PyTuple_CheckExact(seq_o) != 0;
        let is_lst = ffi::PyList_CheckExact(seq_o) != 0;
        if !is_tup && !is_lst {
            return None;
        }
        let n = if is_tup {
            ffi::PyTuple_Size(seq_o)
        } else {
            ffi::PyList_Size(seq_o)
        } as usize;
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            out.push(if is_tup {
                ffi::PyTuple_GetItem(seq_o, i as isize)
            } else {
                ffi::PyList_GetItem(seq_o, i as isize)
            });
        }
        Some(out)
    }
}

#[derive(Clone, Copy)]
enum JoinMode {
    Concat(Option<i64>),
    Stack(i64),
    Vstack,
    Hstack,
    Dstack,
    ColumnStack,
}

impl From<JoinMode> for shape_dyn::JoinMode {
    fn from(m: JoinMode) -> Self {
        match m {
            JoinMode::Concat(ax) => shape_dyn::JoinMode::Concatenate(ax.map(|a| a as isize)),
            JoinMode::Stack(ax) => shape_dyn::JoinMode::Stack(ax as isize),
            JoinMode::Vstack => shape_dyn::JoinMode::Vstack,
            JoinMode::Hstack => shape_dyn::JoinMode::Hstack,
            JoinMode::Dstack => shape_dyn::JoinMode::Dstack,
            JoinMode::ColumnStack => shape_dyn::JoinMode::ColumnStack,
        }
    }
}

unsafe fn join_dyn_raw(
    py: Python<'_>,
    seq_o: *mut PyObject,
    mode: JoinMode,
) -> Option<(DynArray, Option<c_int>)> {
    unsafe {
        let objs = extract_seq(seq_o)?;
        if objs.is_empty() {
            return None;
        }
        let mut inputs = Vec::with_capacity(objs.len());
        for &o in &objs {
            inputs.push(dyn_operand(py, o)?);
        }
        let all_same_num = inputs.iter().all(|(_, n)| *n == inputs[0].1);
        let all_same_dtype = inputs.iter().all(|(a, _)| a.dtype() == inputs[0].0.dtype());
        let all_usual = inputs.iter().all(|(a, n)| type_num(a.dtype()) == Some(*n));
        if !all_usual && !(all_same_num && all_same_dtype) {
            return None;
        }
        let out_num = if all_same_num && all_same_dtype {
            Some(inputs[0].1)
        } else {
            None
        };
        let total: usize = inputs.iter().map(|(a, _)| a.len()).sum();
        let dyn_mode: shape_dyn::JoinMode = mode.into();
        let res = if total >= DETACH_FROM {
            py.detach(|| {
                let refs: Vec<&DynArray> = inputs.iter().map(|(a, _)| a).collect();
                shape_dyn::join(&refs, dyn_mode)
            })
        } else {
            let refs: Vec<&DynArray> = inputs.iter().map(|(a, _)| a).collect();
            shape_dyn::join(&refs, dyn_mode)
        }
        .ok()?;
        Some((res, out_num))
    }
}

unsafe fn join_impl(
    py: Python<'_>,
    t: &Types,
    seq_o: *mut PyObject,
    mode: JoinMode,
    out_o: *mut PyObject,
    dtype_o: *mut PyObject,
    casting_o: *mut PyObject,
) -> Output {
    unsafe {
        if !none_is_null(out_o).is_null()
            || !none_is_null(dtype_o).is_null()
            || !casting_o.is_null()
        {
            return None;
        }
        if t.native {
            let (res, out_num) = join_dyn_raw(py, seq_o, mode)?;
            return Some(to_python(py, res, out_num, false).map_or_else(
                |e| {
                    e.restore(py);
                    null_mut()
                },
                Bound::into_ptr,
            ));
        }
        let objs = extract_seq(seq_o)?;
        if objs.is_empty() {
            return None;
        }
        let mut ops = Vec::with_capacity(objs.len());
        for &o in &objs {
            let mut op = Operand::new(py, t, o)?;
            if op.weight != Weight::Typed {
                return None;
            }
            match mode {
                JoinMode::Concat(None) => op.flatten(),
                JoinMode::Concat(Some(_)) => {
                    if op.ndim == 0 {
                        return None; // NumPy raises ValueError for 0-d in concatenate
                    }
                }
                JoinMode::Stack(_) => {}
                JoinMode::Vstack => {
                    if op.ndim == 0 {
                        op.shape = [1; MAX_NDIM];
                        op.strides = [0; MAX_NDIM];
                        op.ndim = 2;
                    } else if op.ndim == 1 {
                        op.shape[1] = op.shape[0];
                        op.shape[0] = 1;
                        op.strides[1] = op.strides[0];
                        op.strides[0] = 0;
                        op.ndim = 2;
                    }
                }
                JoinMode::Hstack => {}
                JoinMode::Dstack => {
                    if op.ndim == 0 {
                        op.shape = [1; MAX_NDIM];
                        op.strides = [0; MAX_NDIM];
                        op.ndim = 3;
                    } else if op.ndim == 1 {
                        op.shape[1] = op.shape[0];
                        op.shape[0] = 1;
                        op.shape[2] = 1;
                        op.strides[1] = op.strides[0];
                        op.strides[0] = 0;
                        op.strides[2] = 0;
                        op.ndim = 3;
                    } else if op.ndim == 2 {
                        op.shape[2] = 1;
                        op.strides[2] = 0;
                        op.ndim = 3;
                    }
                }
                JoinMode::ColumnStack => {
                    if op.ndim == 0 || op.ndim == 1 {
                        let len = if op.ndim == 0 { 1 } else { op.shape[0] };
                        let st = if op.ndim == 0 { 0 } else { op.strides[0] };
                        op.shape[0] = len;
                        op.shape[1] = 1;
                        op.strides[0] = st;
                        op.strides[1] = 0;
                        op.ndim = 2;
                    }
                }
            }
            ops.push(op);
        }
        // Determine common type.
        let mut kind = ops[0].kind;
        let mut type_num = ops[0].type_num;
        for op in &ops[1..] {
            if op.type_num != type_num {
                let both = kind.promote(op.kind);
                (kind, type_num) = (
                    both,
                    common_number((kind, type_num), (op.kind, op.type_num), both)?,
                );
            }
        }
        for op in &mut ops {
            op.convert(kind);
        }
        let elem_size = kind.size();
        let axis: usize;
        let mut out_shape: Vec<usize>;
        match mode {
            JoinMode::Stack(ax_raw) => {
                let out_ndim = ops[0].ndim + 1;
                if out_ndim > MAX_NDIM {
                    return None;
                }
                axis = position(ax_raw, out_ndim)?;
                let base_shape = ops[0].shape().to_vec();
                if ops.iter().any(|o| o.shape() != base_shape.as_slice()) {
                    return None;
                }
                for o in &mut ops {
                    for i in (axis..o.ndim).rev() {
                        o.shape[i + 1] = o.shape[i];
                        o.strides[i + 1] = o.strides[i];
                    }
                    o.shape[axis] = 1;
                    o.strides[axis] = 0;
                    o.ndim += 1;
                }
                out_shape = ops[0].shape().to_vec();
                out_shape[axis] = ops.len();
            }
            JoinMode::Hstack => {
                let ndim = ops[0].ndim;
                if ndim == 0 {
                    axis = 0;
                    if ops.iter().any(|o| o.ndim != 0) {
                        return None;
                    }
                    for o in &mut ops {
                        o.ndim = 1;
                        o.shape[0] = 1;
                        o.strides[0] = 0;
                    }
                    out_shape = vec![ops.len()];
                } else {
                    axis = usize::from(ndim > 1);
                    out_shape = ops[0].shape().to_vec();
                    out_shape[axis] = 0;
                    for o in &ops {
                        if o.ndim != ndim
                            || (0..ndim).any(|i| i != axis && o.shape[i] != out_shape[i])
                        {
                            return None;
                        }
                        out_shape[axis] += o.shape[axis];
                    }
                }
            }
            JoinMode::Concat(ax_opt) => {
                let ndim = ops[0].ndim;
                axis = match ax_opt {
                    None => 0,
                    Some(a) => position(a, ndim)?,
                };
                out_shape = ops[0].shape().to_vec();
                out_shape[axis] = 0;
                for o in &ops {
                    if o.ndim != ndim || (0..ndim).any(|i| i != axis && o.shape[i] != out_shape[i])
                    {
                        return None;
                    }
                    out_shape[axis] += o.shape[axis];
                }
            }
            JoinMode::Vstack | JoinMode::Dstack | JoinMode::ColumnStack => {
                axis = match mode {
                    JoinMode::Dstack => 2,
                    JoinMode::ColumnStack => 1,
                    _ => 0,
                };
                let ndim = ops[0].ndim;
                out_shape = ops[0].shape().to_vec();
                out_shape[axis] = 0;
                for o in &ops {
                    if o.ndim != ndim || (0..ndim).any(|i| i != axis && o.shape[i] != out_shape[i])
                    {
                        return None;
                    }
                    out_shape[axis] += o.shape[axis];
                }
            }
        }
        let new = new_array(py, t, type_num, &out_shape, 0);
        if new.is_null() {
            return Some(new);
        }
        if !out_shape.contains(&0) {
            let (dst, so) = target::<u8>(new);
            let ndim = out_shape.len();
            let dst_strides: Vec<isize> =
                so[..ndim].iter().map(|s| s / elem_size as isize).collect();
            let mut offset = 0isize;
            for op in &ops {
                let s = op.shape();
                let src_strides = op.elements(s);
                let dp = dst.offset(offset * dst_strides[axis] * elem_size as isize);
                copy_strided_to(
                    s,
                    (op.data(), &src_strides[..ndim]),
                    (dp, &dst_strides),
                    elem_size,
                );
                offset += s[axis] as isize;
            }
        }
        Some(new)
    }
}

pub unsafe fn concatenate(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe {
        let names = [c"arrays", c"axis", c"out", c"dtype", c"casting"];
        let [arrays_o, axis_o, out_o, dtype_o, casting_o] = arguments(names, 3, args, named)?;
        if arrays_o.is_null() {
            return None;
        }
        let ax = if axis_o.is_null() {
            Some(0)
        } else if axis_o == ffi::Py_None() {
            None
        } else {
            Some(integer(axis_o)?)
        };
        join_impl(
            py,
            t,
            arrays_o,
            JoinMode::Concat(ax),
            out_o,
            dtype_o,
            casting_o,
        )
    }
}

pub unsafe fn concat(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe { concatenate(py, t, args, named) }
}

pub unsafe fn stack_py(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let names = [c"arrays", c"axis", c"out", c"dtype", c"casting"];
        let [arrays_o, axis_o, out_o, dtype_o, casting_o] = arguments(names, 3, args, named)?;
        if arrays_o.is_null() {
            return None;
        }
        let ax = if axis_o.is_null() {
            0
        } else {
            integer(axis_o)?
        };
        join_impl(
            py,
            t,
            arrays_o,
            JoinMode::Stack(ax),
            out_o,
            dtype_o,
            casting_o,
        )
    }
}

pub unsafe fn vstack(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let names = [c"tup", c"dtype", c"casting"];
        let [tup_o, dtype_o, casting_o] = arguments(names, 1, args, named)?;
        if tup_o.is_null() {
            return None;
        }
        join_impl(
            py,
            t,
            tup_o,
            JoinMode::Vstack,
            null_mut(),
            dtype_o,
            casting_o,
        )
    }
}

pub unsafe fn hstack(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let names = [c"tup", c"dtype", c"casting"];
        let [tup_o, dtype_o, casting_o] = arguments(names, 1, args, named)?;
        if tup_o.is_null() {
            return None;
        }
        join_impl(
            py,
            t,
            tup_o,
            JoinMode::Hstack,
            null_mut(),
            dtype_o,
            casting_o,
        )
    }
}

pub unsafe fn dstack(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let [tup_o] = arguments([c"tup"], 1, args, named)?;
        if tup_o.is_null() {
            return None;
        }
        join_impl(
            py,
            t,
            tup_o,
            JoinMode::Dstack,
            null_mut(),
            null_mut(),
            null_mut(),
        )
    }
}

pub unsafe fn column_stack(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe {
        let [tup_o] = arguments([c"tup"], 1, args, named)?;
        if tup_o.is_null() {
            return None;
        }
        join_impl(
            py,
            t,
            tup_o,
            JoinMode::ColumnStack,
            null_mut(),
            null_mut(),
            null_mut(),
        )
    }
}

pub unsafe fn block(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let [arrays_o] = arguments([c"arrays"], 1, args, named)?;
        if arrays_o.is_null() {
            return None;
        }
        if t.native {
            let outer = extract_seq(arrays_o)?;
            if outer.is_empty() {
                return None;
            }
            if outer
                .iter()
                .all(|&o| operand(Borrowed::from_ptr(py, o).as_any()).is_some())
            {
                return join_impl(
                    py,
                    t,
                    arrays_o,
                    JoinMode::Hstack,
                    null_mut(),
                    null_mut(),
                    null_mut(),
                );
            }
            let mut rows = Vec::with_capacity(outer.len());
            for &row_o in &outer {
                rows.push(join_dyn_raw(py, row_o, JoinMode::Hstack)?);
            }
            let all_same_num = rows.iter().all(|(_, n)| *n == rows[0].1 && n.is_some());
            let all_same_dtype = rows.iter().all(|(a, _)| a.dtype() == rows[0].0.dtype());
            let all_usual = rows
                .iter()
                .all(|(a, n)| n.is_none() || type_num(a.dtype()) == *n);
            if !all_usual && !(all_same_num && all_same_dtype) {
                return None;
            }
            let out_num = if all_same_num && all_same_dtype {
                rows[0].1
            } else {
                None
            };
            let refs: Vec<&DynArray> = rows.iter().map(|(a, _)| a).collect();
            let res = shape_dyn::join(&refs, shape_dyn::JoinMode::Vstack).ok()?;
            return Some(to_python(py, res, out_num, false).map_or_else(
                |e| {
                    e.restore(py);
                    null_mut()
                },
                Bound::into_ptr,
            ));
        }
        // Fast path for 1-level list/tuple (hstack) or 2-level nested list/tuple (vstack of hstacks).
        let outer = extract_seq(arrays_o)?;
        if outer.is_empty() {
            return None;
        }
        if outer.iter().all(|&o| fields(t, o).is_some()) {
            return join_impl(
                py,
                t,
                arrays_o,
                JoinMode::Hstack,
                null_mut(),
                null_mut(),
                null_mut(),
            );
        }
        let mut rows = Vec::with_capacity(outer.len());
        for &row_o in &outer {
            let Some(row) = join_impl(
                py,
                t,
                row_o,
                JoinMode::Hstack,
                null_mut(),
                null_mut(),
                null_mut(),
            ) else {
                for r in rows {
                    ffi::Py_DECREF(r);
                }
                return None;
            };
            if row.is_null() {
                for r in rows {
                    ffi::Py_DECREF(r);
                }
                return Some(null_mut());
            }
            rows.push(row);
        }
        let row_tup = tuple(rows);
        let res = join_impl(
            py,
            t,
            row_tup,
            JoinMode::Vstack,
            null_mut(),
            null_mut(),
            null_mut(),
        );
        ffi::Py_DECREF(row_tup);
        res
    }
}

unsafe fn split_core(
    py: Python<'_>,
    t: &Types,
    ary_o: *mut PyObject,
    spec_o: *mut PyObject,
    axis_raw: i64,
    equal_only: bool,
    as_tuple: bool,
) -> Output {
    unsafe {
        if t.native {
            let (a, num) = dyn_operand(py, ary_o)?;
            let views = if ffi::PyLong_CheckExact(spec_o) != 0 {
                let n = usize::try_from(integer(spec_o)?).ok()?;
                shape_dyn::split_sections(&a, n, axis_raw as isize, equal_only).ok()?
            } else {
                let indices = parse_isize_seq(spec_o)?;
                if ffi::PyLong_CheckExact(spec_o) != 0 {
                    return None;
                }
                shape_dyn::split_indices(&a, &indices, axis_raw as isize).ok()?
            };
            let mut out = Vec::with_capacity(views.len());
            for v in views {
                match to_python(py, v, Some(num), false) {
                    Ok(obj) => out.push(obj.into_ptr()),
                    Err(e) => {
                        for p in out {
                            ffi::Py_DECREF(p);
                        }
                        e.restore(py);
                        return Some(null_mut());
                    }
                }
            }
            drop(a);
            return Some(if as_tuple { tuple(out) } else { list(out) });
        }
        let (base, data, type_num, _, writeable, shape, strides) = raw_info(t, ary_o)?;
        let ndim = shape.len();
        let axis = position(axis_raw, ndim)?;
        let len = shape[axis];
        let mut cuts = Vec::new();
        if ffi::PyLong_CheckExact(spec_o) != 0 {
            let n = integer(spec_o)?;
            if n <= 0 {
                return None;
            }
            let n = n as usize;
            if equal_only && !len.is_multiple_of(n) {
                return None;
            }
            let base_sz = len / n;
            let rem = len % n;
            let mut acc = 0usize;
            for i in 0..n - 1 {
                acc += base_sz + usize::from(i < rem);
                cuts.push(acc);
            }
        } else {
            let is_tup = ffi::PyTuple_CheckExact(spec_o) != 0;
            let is_lst = ffi::PyList_CheckExact(spec_o) != 0;
            if !is_tup && !is_lst {
                return None;
            }
            let m = if is_tup {
                ffi::PyTuple_Size(spec_o)
            } else {
                ffi::PyList_Size(spec_o)
            } as usize;
            for i in 0..m {
                let item = if is_tup {
                    ffi::PyTuple_GetItem(spec_o, i as isize)
                } else {
                    ffi::PyList_GetItem(spec_o, i as isize)
                };
                let idx = integer(item)?;
                let resolved = if idx < 0 {
                    (idx + len as i64).max(0) as usize
                } else {
                    (idx as usize).min(len)
                };
                cuts.push(resolved);
            }
        }
        let mut out = Vec::with_capacity(cuts.len() + 1);
        let mut prev = 0isize;
        for &cur_u in cuts.iter().chain(std::iter::once(&len)) {
            let cur = cur_u as isize;
            let count = (cur - prev).max(0) as usize;
            let mut ns = shape.clone();
            ns[axis] = count;
            let ptr = if count == 0 {
                data
            } else {
                data.wrapping_offset(prev * strides[axis])
            };
            let Some(v) = view_from(py, t, base, type_num, &ns, &strides, ptr, writeable) else {
                for p in out {
                    ffi::Py_DECREF(p);
                }
                return None;
            };
            if v.is_null() {
                for p in out {
                    ffi::Py_DECREF(p);
                }
                return Some(null_mut());
            }
            out.push(v);
            prev = cur;
        }
        Some(if as_tuple { tuple(out) } else { list(out) })
    }
}

/// Takes ownership of every item reference and builds a Python list, or decrefs all on null.
pub(crate) unsafe fn list(items: Vec<*mut PyObject>) -> *mut PyObject {
    unsafe {
        let result = match items.iter().any(|x| x.is_null()) {
            true => null_mut(),
            false => ffi::PyList_New(items.len() as isize),
        };
        for (i, item) in items.into_iter().enumerate() {
            if result.is_null() {
                ffi::Py_XDECREF(item);
            } else {
                ffi::PyList_SetItem(result, i as isize, item);
            }
        }
        result
    }
}

pub unsafe fn split(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let [ary, spec, ax] = arguments([c"ary", c"indices_or_sections", c"axis"], 3, args, named)?;
        if ary.is_null() || spec.is_null() {
            return None;
        }
        let axis = if ax.is_null() { 0 } else { integer(ax)? };
        split_core(py, t, ary, spec, axis, true, false)
    }
}

pub unsafe fn array_split(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe {
        let [ary, spec, ax] = arguments([c"ary", c"indices_or_sections", c"axis"], 3, args, named)?;
        if ary.is_null() || spec.is_null() {
            return None;
        }
        let axis = if ax.is_null() { 0 } else { integer(ax)? };
        split_core(py, t, ary, spec, axis, false, false)
    }
}

pub unsafe fn hsplit(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let [ary, spec] = arguments([c"ary", c"indices_or_sections"], 2, args, named)?;
        if ary.is_null() || spec.is_null() {
            return None;
        }
        let ndim = if t.native {
            dyn_operand(py, ary)?.0.ndim()
        } else {
            array(t, ary)?.ndim
        };
        if ndim == 0 {
            return None;
        }
        let axis = i64::from(ndim > 1);
        split_core(py, t, ary, spec, axis, true, false)
    }
}

pub unsafe fn vsplit(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let [ary, spec] = arguments([c"ary", c"indices_or_sections"], 2, args, named)?;
        if ary.is_null() || spec.is_null() {
            return None;
        }
        let ndim = if t.native {
            dyn_operand(py, ary)?.0.ndim()
        } else {
            array(t, ary)?.ndim
        };
        if ndim < 2 {
            return None;
        }
        split_core(py, t, ary, spec, 0, true, false)
    }
}

pub unsafe fn dsplit(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let [ary, spec] = arguments([c"ary", c"indices_or_sections"], 2, args, named)?;
        if ary.is_null() || spec.is_null() {
            return None;
        }
        let ndim = if t.native {
            dyn_operand(py, ary)?.0.ndim()
        } else {
            array(t, ary)?.ndim
        };
        if ndim < 3 {
            return None;
        }
        split_core(py, t, ary, spec, 2, true, false)
    }
}

pub unsafe fn unstack(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let [x_o, ax_o] = arguments([c"x", c"axis"], 1, args, named)?;
        if x_o.is_null() {
            return None;
        }
        if t.native {
            let (a, num) = dyn_operand(py, x_o)?;
            let ax = if ax_o.is_null() {
                0
            } else {
                integer(ax_o)? as isize
            };
            let views = shape_dyn::unstack(&a, ax).ok()?;
            let mut out = Vec::with_capacity(views.len());
            for v in views {
                match to_python(py, v, Some(num), false) {
                    Ok(obj) => out.push(obj.into_ptr()),
                    Err(e) => {
                        for p in out {
                            ffi::Py_DECREF(p);
                        }
                        e.restore(py);
                        return Some(null_mut());
                    }
                }
            }
            drop(a);
            return Some(tuple(out));
        }
        let (base, data, type_num, _, writeable, shape, strides) = raw_info(t, x_o)?;
        let ndim = shape.len();
        if ndim == 0 {
            return None;
        }
        let ax = position(if ax_o.is_null() { 0 } else { integer(ax_o)? }, ndim)?;
        let len = shape[ax];
        let mut ns = shape;
        ns.remove(ax);
        let st_ax = strides[ax];
        let mut nst = strides;
        nst.remove(ax);
        let mut out = Vec::with_capacity(len);
        for i in 0..len {
            let ptr = data.wrapping_offset(i as isize * st_ax);
            let Some(v) = view_from(py, t, base, type_num, &ns, &nst, ptr, writeable) else {
                for p in out {
                    ffi::Py_DECREF(p);
                }
                return None;
            };
            if v.is_null() {
                for p in out {
                    ffi::Py_DECREF(p);
                }
                return Some(null_mut());
            }
            out.push(v);
        }
        Some(tuple(out))
    }
}

unsafe fn flip_axes(py: Python<'_>, t: &Types, a_o: *mut PyObject, axes: &[usize]) -> Output {
    unsafe {
        let (base, mut data, type_num, _, writeable, shape, mut strides) = raw_info(t, a_o)?;
        for &ax in axes {
            if shape[ax] > 1 {
                data = data.wrapping_offset((shape[ax] as isize - 1) * strides[ax]);
            }
            strides[ax] = -strides[ax];
        }
        view_from(py, t, base, type_num, &shape, &strides, data, writeable)
    }
}

pub unsafe fn flip(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let [m_o, ax_o] = arguments([c"m", c"axis"], 2, args, named)?;
        if m_o.is_null() {
            return None;
        }
        if t.native {
            let (a, num) = dyn_operand(py, m_o)?;
            let axes = if none_is_null(ax_o).is_null() {
                None
            } else {
                Some(parse_isize_seq(ax_o)?)
            };
            let res = shape_dyn::flip(&a, axes.as_deref()).ok()?;
            return Some(to_py_keep(py, res, num, a));
        }
        let a = array(t, m_o)?;
        let axes: Vec<usize> = if none_is_null(ax_o).is_null() {
            (0..a.ndim).collect()
        } else if ffi::PyLong_CheckExact(ax_o) != 0 {
            vec![position(integer(ax_o)?, a.ndim)?]
        } else {
            let seq = parse_axes_seq(ax_o, a.ndim)?;
            let mut seen = [false; MAX_NDIM];
            for &ax in &seq {
                if std::mem::replace(&mut seen[ax], true) {
                    return None;
                }
            }
            seq
        };
        flip_axes(py, t, m_o, &axes)
    }
}

pub unsafe fn fliplr(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let [m_o] = arguments([c"m"], 1, args, named)?;
        if m_o.is_null() {
            return None;
        }
        if t.native {
            let (a, num) = dyn_operand(py, m_o)?;
            if a.ndim() < 2 {
                return None;
            }
            let res = shape_dyn::flip(&a, Some(&[1])).ok()?;
            return Some(to_py_keep(py, res, num, a));
        }
        let a = array(t, m_o)?;
        if a.ndim < 2 {
            return None;
        }
        flip_axes(py, t, m_o, &[1])
    }
}

pub unsafe fn flipud(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let [m_o] = arguments([c"m"], 1, args, named)?;
        if m_o.is_null() {
            return None;
        }
        if t.native {
            let (a, num) = dyn_operand(py, m_o)?;
            if a.ndim() < 1 {
                return None;
            }
            let res = shape_dyn::flip(&a, Some(&[0])).ok()?;
            return Some(to_py_keep(py, res, num, a));
        }
        let a = array(t, m_o)?;
        if a.ndim < 1 {
            return None;
        }
        flip_axes(py, t, m_o, &[0])
    }
}

pub unsafe fn rot90(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let [m_o, k_o, axes_o] = arguments([c"m", c"k", c"axes"], 3, args, named)?;
        if m_o.is_null() {
            return None;
        }
        let k = if k_o.is_null() {
            1
        } else {
            integer(k_o)? as isize
        };
        if t.native {
            let (a, num) = dyn_operand(py, m_o)?;
            let axes = if axes_o.is_null() {
                (0isize, 1isize)
            } else {
                let seq = parse_isize_seq(axes_o)?;
                if ffi::PyLong_CheckExact(axes_o) != 0 || seq.len() != 2 {
                    return None;
                }
                (seq[0], seq[1])
            };
            let res = shape_dyn::rot90(&a, k, axes).ok()?;
            return Some(to_py_keep(py, res, num, a));
        }
        let (base, mut data, type_num, _, writeable, mut shape, mut strides) = raw_info(t, m_o)?;
        let ndim = shape.len();
        if ndim < 2 {
            return None;
        }
        let (a0, a1) = if axes_o.is_null() {
            (0usize, 1usize)
        } else {
            let seq = parse_axes_seq(axes_o, ndim)?;
            if seq.len() != 2 || seq[0] == seq[1] {
                return None;
            }
            (seq[0], seq[1])
        };
        let flip_one = |ax: usize, ptr: &mut *mut u8, st: &mut [isize]| {
            if shape[ax] > 1 {
                *ptr = ptr.wrapping_offset((shape[ax] as isize - 1) * st[ax]);
            }
            st[ax] = -st[ax];
        };
        match k.rem_euclid(4) {
            0 => {}
            1 => {
                flip_one(a1, &mut data, &mut strides);
                shape.swap(a0, a1);
                strides.swap(a0, a1);
            }
            2 => {
                flip_one(a0, &mut data, &mut strides);
                flip_one(a1, &mut data, &mut strides);
            }
            _ => {
                flip_one(a0, &mut data, &mut strides);
                shape.swap(a0, a1);
                strides.swap(a0, a1);
            }
        }
        view_from(py, t, base, type_num, &shape, &strides, data, writeable)
    }
}

pub unsafe fn roll(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let [a_o, shift_o, axis_o] = arguments([c"a", c"shift", c"axis"], 3, args, named)?;
        if a_o.is_null() || shift_o.is_null() {
            return None;
        }
        if t.native {
            let (a, num) = dyn_operand(py, a_o)?;
            if a.ndim() == 0 {
                return None;
            }
            let ax = if none_is_null(axis_o).is_null() {
                None
            } else if ffi::PyLong_CheckExact(axis_o) != 0 && ffi::PyLong_CheckExact(shift_o) != 0 {
                Some(integer(axis_o)? as isize)
            } else {
                return None;
            };
            let shift = integer(shift_o)? as isize;
            let res = if a.len() >= DETACH_FROM {
                py.detach(|| shape_dyn::roll(&a, shift, ax))
            } else {
                shape_dyn::roll(&a, shift, ax)
            }
            .ok()?;
            return Some(to_py_keep(py, res, num, a));
        }
        let mut a = array(t, a_o)?;
        let elem_size = a.kind.size();
        if none_is_null(axis_o).is_null() {
            let orig_shape = a.shape().to_vec();
            let shift = integer(shift_o)? as isize;
            a.flatten();
            let n = a.shape[0];
            let new = new_array(py, t, a.type_num, &orig_shape, 0);
            if new.is_null() || n == 0 {
                return Some(new);
            }
            let (dst, _) = target::<u8>(new);
            let sa = [a.strides[0] / elem_size as isize];
            let sd = [1isize];
            roll_raw(&[n], 0, shift, (a.data(), &sa), (dst, &sd), elem_size);
            return Some(new);
        }
        if ffi::PyLong_CheckExact(shift_o) == 0 || ffi::PyLong_CheckExact(axis_o) == 0 {
            return None; // multi-axis tuple roll falls back to NumPy
        }
        let shift = integer(shift_o)? as isize;
        let axis = position(integer(axis_o)?, a.ndim)?;
        let shape = a.shape();
        let new = new_array(py, t, a.type_num, shape, 0);
        if new.is_null() {
            return Some(new);
        }
        if !shape.contains(&0) {
            let (dst, so) = target::<u8>(new);
            let sa = a.elements(shape);
            let sd: Vec<isize> = so[..a.ndim]
                .iter()
                .map(|s| s / elem_size as isize)
                .collect();
            roll_raw(
                shape,
                axis,
                shift,
                (a.data(), &sa[..a.ndim]),
                (dst, &sd),
                elem_size,
            );
        }
        Some(new)
    }
}

pub unsafe fn repeat(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let [a_o, rep_o, axis_o] = arguments([c"a", c"repeats", c"axis"], 3, args, named)?;
        if a_o.is_null() || rep_o.is_null() {
            return None;
        }
        if t.native {
            let (a, num) = dyn_operand(py, a_o)?;
            if a.ndim() == 0 {
                return None;
            }
            let ax = if none_is_null(axis_o).is_null() {
                None
            } else {
                Some(integer(axis_o)? as isize)
            };
            let reps = if ffi::PyLong_CheckExact(rep_o) != 0 {
                vec![usize::try_from(integer(rep_o)?).ok()?]
            } else {
                let items = extract_seq(rep_o)?;
                let mut v = Vec::with_capacity(items.len());
                for item in items {
                    v.push(usize::try_from(integer(item)?).ok()?);
                }
                v
            };
            let res = if a.len() >= DETACH_FROM {
                py.detach(|| shape_dyn::repeat(&a, &reps, ax))
            } else {
                shape_dyn::repeat(&a, &reps, ax)
            }
            .ok()?;
            return Some(to_py_keep(py, res, num, a));
        }
        let mut a = array(t, a_o)?;
        let elem_size = a.kind.size();
        if none_is_null(axis_o).is_null() {
            a.flatten();
        }
        let axis = if none_is_null(axis_o).is_null() {
            0
        } else {
            position(integer(axis_o)?, a.ndim)?
        };
        let shape = a.shape();
        let reps: Vec<usize> = if ffi::PyLong_CheckExact(rep_o) != 0 {
            vec![usize::try_from(integer(rep_o)?).ok()?]
        } else {
            let is_tup = ffi::PyTuple_CheckExact(rep_o) != 0;
            let is_lst = ffi::PyList_CheckExact(rep_o) != 0;
            if !is_tup && !is_lst {
                return None;
            }
            let n = if is_tup {
                ffi::PyTuple_Size(rep_o)
            } else {
                ffi::PyList_Size(rep_o)
            } as usize;
            let mut v = Vec::with_capacity(n);
            for i in 0..n {
                let item = if is_tup {
                    ffi::PyTuple_GetItem(rep_o, i as isize)
                } else {
                    ffi::PyList_GetItem(rep_o, i as isize)
                };
                v.push(usize::try_from(integer(item)?).ok()?);
            }
            if v.len() != 1 && v.len() != shape[axis] {
                return None;
            }
            v
        };
        let new_len = if reps.len() == 1 {
            shape[axis].checked_mul(reps[0])?
        } else {
            reps.iter().sum()
        };
        let mut out_shape = shape.to_vec();
        out_shape[axis] = new_len;
        let new = new_array(py, t, a.type_num, &out_shape, 0);
        if new.is_null() {
            return Some(new);
        }
        if !out_shape.contains(&0) {
            let (dst, so) = target::<u8>(new);
            let sa = a.elements(shape);
            let sd: Vec<isize> = so[..a.ndim]
                .iter()
                .map(|s| s / elem_size as isize)
                .collect();
            repeat_raw(
                shape,
                axis,
                &reps,
                (a.data(), &sa[..a.ndim]),
                (dst, &sd),
                elem_size,
            );
        }
        Some(new)
    }
}

pub unsafe fn tile(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let [a_o, reps_o] = arguments([c"A", c"reps"], 2, args, named)?;
        if a_o.is_null() || reps_o.is_null() {
            return None;
        }
        if t.native {
            let (a, num) = dyn_operand(py, a_o)?;
            if a.ndim() == 0 {
                return None;
            }
            let reps = parse_plain_shape(reps_o)?;
            let res = if a.len() >= DETACH_FROM {
                py.detach(|| shape_dyn::tile(&a, &reps))
            } else {
                shape_dyn::tile(&a, &reps)
            }
            .ok()?;
            return Some(to_py_keep(py, res, num, a));
        }
        let a = array(t, a_o)?;
        let reps = parse_plain_shape(reps_o)?;
        let ndim = a.ndim.max(reps.len());
        if ndim > MAX_NDIM || ndim == 0 {
            return None;
        }
        let mut out_shape = vec![1usize; ndim];
        let a_lead = ndim - a.ndim;
        let r_lead = ndim - reps.len();
        for (i, &d) in a.shape().iter().enumerate() {
            out_shape[a_lead + i] *= d;
        }
        for (i, &r) in reps.iter().enumerate() {
            out_shape[r_lead + i] = out_shape[r_lead + i].checked_mul(r)?;
        }
        let elem_size = a.kind.size();
        let new = new_array(py, t, a.type_num, &out_shape, 0);
        if new.is_null() {
            return Some(new);
        }
        if !out_shape.contains(&0) {
            let (dst, so) = target::<u8>(new);
            let sa = a.elements(a.shape());
            let sd: Vec<isize> = so[..ndim].iter().map(|s| s / elem_size as isize).collect();
            tile_raw(
                a.shape(),
                (a.data(), &sa[..a.ndim]),
                &out_shape,
                (dst, &sd),
                elem_size,
            );
        }
        Some(new)
    }
}

pub unsafe fn ndim(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let [a_o] = arguments([c"a"], 1, args, named)?;
        if a_o.is_null() {
            return None;
        }
        if t.native {
            let a = dyn_array(Borrowed::from_ptr(py, a_o).as_any())?;
            return Some(ffi::PyLong_FromLong(a.ndim() as c_long));
        }
        let f = fields(t, a_o)?;
        Some(ffi::PyLong_FromLong(f.nd as c_long))
    }
}

pub unsafe fn shape_py(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let [a_o] = arguments([c"a"], 1, args, named)?;
        if a_o.is_null() {
            return None;
        }
        if t.native {
            let a = dyn_array(Borrowed::from_ptr(py, a_o).as_any())?;
            let shape = a.shape();
            let tup = ffi::PyTuple_New(shape.len() as isize);
            if tup.is_null() {
                return Some(null_mut());
            }
            for (i, &d) in shape.iter().enumerate() {
                let item = ffi::PyLong_FromSize_t(d);
                if item.is_null() {
                    ffi::Py_DECREF(tup);
                    return Some(null_mut());
                }
                ffi::PyTuple_SetItem(tup, i as isize, item);
            }
            return Some(tup);
        }
        let f = fields(t, a_o)?;
        let nd = f.nd as usize;
        let tup = ffi::PyTuple_New(nd as isize);
        if tup.is_null() {
            return Some(null_mut());
        }
        for i in 0..nd {
            let item = ffi::PyLong_FromSsize_t(*f.dimensions.add(i));
            if item.is_null() {
                ffi::Py_DECREF(tup);
                return Some(null_mut());
            }
            ffi::PyTuple_SetItem(tup, i as isize, item);
        }
        Some(tup)
    }
}

pub unsafe fn size(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let [a_o, axis_o] = arguments([c"a", c"axis"], 2, args, named)?;
        if a_o.is_null() {
            return None;
        }
        if t.native {
            let a = dyn_array(Borrowed::from_ptr(py, a_o).as_any())?;
            let val = if none_is_null(axis_o).is_null() {
                a.len()
            } else {
                let ax = position(integer(axis_o)?, a.ndim())?;
                a.shape()[ax]
            };
            return Some(ffi::PyLong_FromSize_t(val));
        }
        let f = fields(t, a_o)?;
        let nd = f.nd as usize;
        let val = if none_is_null(axis_o).is_null() {
            let mut prod = 1isize;
            for i in 0..nd {
                prod *= *f.dimensions.add(i);
            }
            prod
        } else {
            let ax = position(integer(axis_o)?, nd)?;
            *f.dimensions.add(ax)
        };
        Some(ffi::PyLong_FromSsize_t(val))
    }
}

/// For the tests: runs a shape/index/sort function by name in the core and returns whether the
/// core handled it (returning `false` if it would fall back to NumPy).
#[pyfunction]
#[pyo3(signature = (name, *args, **kwargs))]
pub fn _shape_by_core(
    py: Python<'_>,
    name: &str,
    args: &Bound<'_, pyo3::types::PyTuple>,
    kwargs: Option<&Bound<'_, pyo3::types::PyDict>>,
) -> PyResult<bool> {
    let t = crate::array::types(py);
    let ptrs: Vec<_> = args.iter_borrowed().map(|x| x.as_ptr()).collect();
    let kws: Vec<_> = kwargs
        .into_iter()
        .flatten()
        .map(|(k, v)| (k.as_ptr(), v.as_ptr()))
        .collect();
    // SAFETY: `ptrs` and `kws` point to valid Python objects kept alive by `args`/`kwargs`.
    unsafe {
        let res = match name {
            "reshape" => reshape(py, t, &ptrs, &kws),
            "ravel" => ravel(py, t, &ptrs, &kws),
            "flatten" => flatten(py, t, &ptrs, &kws),
            "transpose" => transpose(py, t, &ptrs, &kws),
            "permute_dims" => permute_dims(py, t, &ptrs, &kws),
            "matrix_transpose" => matrix_transpose(py, t, &ptrs, &kws),
            "swapaxes" => swapaxes(py, t, &ptrs, &kws),
            "moveaxis" => moveaxis(py, t, &ptrs, &kws),
            "rollaxis" => rollaxis(py, t, &ptrs, &kws),
            "squeeze" => squeeze(py, t, &ptrs, &kws),
            "expand_dims" => expand_dims(py, t, &ptrs, &kws),
            "atleast_1d" => atleast_1d(py, t, &ptrs, &kws),
            "atleast_2d" => atleast_2d(py, t, &ptrs, &kws),
            "atleast_3d" => atleast_3d(py, t, &ptrs, &kws),
            "broadcast_to" => broadcast_to(py, t, &ptrs, &kws),
            "broadcast_arrays" => broadcast_arrays(py, t, &ptrs, &kws),
            "broadcast_shapes" => broadcast_shapes_py(py, t, &ptrs, &kws),
            "concatenate" => concatenate(py, t, &ptrs, &kws),
            "concat" => concat(py, t, &ptrs, &kws),
            "stack" => stack_py(py, t, &ptrs, &kws),
            "vstack" => vstack(py, t, &ptrs, &kws),
            "hstack" => hstack(py, t, &ptrs, &kws),
            "dstack" => dstack(py, t, &ptrs, &kws),
            "column_stack" => column_stack(py, t, &ptrs, &kws),
            "block" => block(py, t, &ptrs, &kws),
            "split" => split(py, t, &ptrs, &kws),
            "array_split" => array_split(py, t, &ptrs, &kws),
            "hsplit" => hsplit(py, t, &ptrs, &kws),
            "vsplit" => vsplit(py, t, &ptrs, &kws),
            "dsplit" => dsplit(py, t, &ptrs, &kws),
            "unstack" => unstack(py, t, &ptrs, &kws),
            "flip" => flip(py, t, &ptrs, &kws),
            "fliplr" => fliplr(py, t, &ptrs, &kws),
            "flipud" => flipud(py, t, &ptrs, &kws),
            "rot90" => rot90(py, t, &ptrs, &kws),
            "roll" => roll(py, t, &ptrs, &kws),
            "repeat" => repeat(py, t, &ptrs, &kws),
            "tile" => tile(py, t, &ptrs, &kws),
            "ndim" => ndim(py, t, &ptrs, &kws),
            "shape" => shape_py(py, t, &ptrs, &kws),
            "size" => size(py, t, &ptrs, &kws),
            "take" => crate::index::take(py, t, &ptrs, &kws),
            "nonzero" => crate::index::nonzero(py, t, &ptrs, &kws),
            "flatnonzero" => crate::index::flatnonzero(py, t, &ptrs, &kws),
            "count_nonzero" => crate::index::count_nonzero(py, t, &ptrs, &kws),
            "bincount" => crate::index::bincount(py, t, &ptrs, &kws),
            "histogram" => crate::index::histogram(py, t, &ptrs, &kws),
            "sort" => crate::sort::sorted(py, t, &ptrs, &kws),
            "argsort" => crate::sort::argsort(py, t, &ptrs, &kws),
            "partition" => crate::sort::partitioned(py, t, &ptrs, &kws),
            "argpartition" => crate::sort::argpartition(py, t, &ptrs, &kws),
            "cumsum" => crate::sort::cumsum(py, t, &ptrs, &kws),
            "cumprod" => crate::sort::cumprod(py, t, &ptrs, &kws),
            "searchsorted" => crate::sort::searchsorted(py, t, &ptrs, &kws),
            "median" => crate::sort::median(py, t, &ptrs, &kws),
            "percentile" => crate::sort::percentile(py, t, &ptrs, &kws),
            "quantile" => crate::sort::quantile(py, t, &ptrs, &kws),
            "unique" => crate::sort::unique(py, t, &ptrs, &kws),
            _ => {
                return Err(pyo3::exceptions::PyTypeError::new_err(
                    "not a shape/index/sort function",
                ));
            }
        };
        match res {
            Some(p) if p.is_null() => Err(PyErr::fetch(py)),
            Some(p) => {
                ffi::Py_DECREF(p);
                Ok(true)
            }
            None => Ok(false),
        }
    }
}
