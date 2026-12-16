//! Array manipulation, copying, casting, indexing, and bit-packing Python bindings.

use std::ffi::{CStr, c_int};
use std::ptr::{null, null_mut};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use numers::manip_dyn::{self, Layout};
use numers::raw::{
    self, RawBool, broadcast_strides, copy_strided_c, copy_strided_f, copy_strided_to,
    diagonal_layout, fill_diagonal_raw, fill_repeat, packbits_raw, pad_raw, put_along_axis_raw,
    ravel_multi_index_raw, resize_raw, resolve_index, take_along_axis_raw, trim_bounds,
    unpackbits_raw, unravel_index_raw,
};
use numers::ufunc::Arg;
use numers::{
    BitOrder, DType, DynArray, Element, IndexMode, MAX_NDIM, Operand as CoreOperand, PadMode,
    broadcast_shapes, linalg_dyn, shape_dyn,
};
use numpy::npyffi::{
    NPY_ARRAY_C_CONTIGUOUS, NPY_ARRAY_F_CONTIGUOUS, NPY_ARRAY_OWNDATA, NPY_ARRAY_WRITEABLE,
    NPY_TYPES, PY_ARRAY_API,
};
use pyo3::ffi::{self, PyObject};
use pyo3::prelude::*;

use crate::array::{Types, fields};
use crate::bridge::{operand, to_python, type_num};
use crate::create_fn::parse_dtype;
use crate::function::{Named, arguments};
use crate::index::{columns, select as index_compress};
use crate::operand::{Kind, Operand, Weight, with_type};
use crate::reduce::{flag, integer};
use crate::shape_fn::{parse_order_cf, raw_info, view_from};
use crate::sort::{array, none_is_null, position, row, target, tuple};
use crate::ufunc::{Op, WARN_ON_WRITE, common, memory_order, new_array, new_scalar};

type Output = Option<*mut PyObject>;

/// Holds temporary `PyObject` arrays materialized from Python lists/tuples until function exit.
#[derive(Default)]
struct Arena(Vec<*mut PyObject>);

impl Drop for Arena {
    fn drop(&mut self) {
        for p in self.0.drain(..) {
            unsafe { ffi::Py_DECREF(p) };
        }
    }
}

impl Arena {
    unsafe fn get(&mut self, py: Python<'_>, t: &Types, obj: *mut PyObject) -> Option<Operand> {
        unsafe {
            if let Some(op) = Operand::new(py, t, obj) {
                return Some(op);
            }
            if ffi::PyList_CheckExact(obj) == 0 && ffi::PyTuple_CheckExact(obj) == 0 {
                return None;
            }
            let arr = PY_ARRAY_API.PyArray_FromAny(
                py,
                obj,
                null_mut(),
                0,
                MAX_NDIM as c_int,
                0,
                null_mut(),
            );
            if arr.is_null() {
                ffi::PyErr_Clear();
                return None;
            }
            let op = fields(t, arr).and_then(|f| Operand::from_array(f));
            if op.is_some() {
                self.0.push(arr);
            } else {
                ffi::Py_DECREF(arr);
            }
            op
        }
    }
}

/// Lossless intermediate element representation so cross-dtype casting needs only 11+11
/// monomorphizations instead of 11x11 nested `with_type!`.
#[derive(Clone, Copy)]
enum Val {
    I(i64),
    U(u64),
    F32(f32),
    F64(f64),
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Casting {
    No,
    Equiv,
    Safe,
    SameKind,
    Unsafe,
}

pub(crate) fn can_cast(from: Kind, to: Kind, mode: Casting) -> bool {
    if from == to {
        return true;
    }
    match mode {
        Casting::No | Casting::Equiv => false,
        Casting::Unsafe => true,
        Casting::Safe => {
            use Kind::*;
            match from {
                Bool => true,
                U8 => matches!(to, U16 | U32 | U64 | I16 | I32 | I64 | F32 | F64),
                I8 => matches!(to, I16 | I32 | I64 | F32 | F64),
                U16 => matches!(to, U32 | U64 | I32 | I64 | F32 | F64),
                I16 => matches!(to, I32 | I64 | F32 | F64),
                U32 => matches!(to, U64 | I64 | F64),
                I32 => matches!(to, I64 | F64),
                F32 => matches!(to, F64),
                U64 | I64 | F64 => false,
            }
        }
        Casting::SameKind => {
            can_cast(from, to, Casting::Safe)
                || (from.is_float() && to.is_float())
                || (from != Kind::Bool && !from.is_float() && to != Kind::Bool && !to.is_float())
        }
    }
}

unsafe fn ascii_eq(obj: *mut PyObject, s: &CStr) -> bool {
    unsafe {
        ffi::PyUnicode_CheckExact(obj) != 0
            && ffi::PyUnicode_CompareWithASCIIString(obj, s.as_ptr()) == 0
    }
}

pub(crate) unsafe fn parse_casting(obj: *mut PyObject, default: Casting) -> Option<Casting> {
    unsafe {
        if none_is_null(obj).is_null() {
            return Some(default);
        }
        if ascii_eq(obj, c"no") {
            Some(Casting::No)
        } else if ascii_eq(obj, c"equiv") {
            Some(Casting::Equiv)
        } else if ascii_eq(obj, c"safe") {
            Some(Casting::Safe)
        } else if ascii_eq(obj, c"same_kind") {
            Some(Casting::SameKind)
        } else if ascii_eq(obj, c"unsafe") {
            Some(Casting::Unsafe)
        } else {
            None
        }
    }
}

unsafe fn parse_index_mode(obj: *mut PyObject) -> Option<IndexMode> {
    unsafe {
        if none_is_null(obj).is_null() || ascii_eq(obj, c"raise") {
            Some(IndexMode::Raise)
        } else if ascii_eq(obj, c"wrap") {
            Some(IndexMode::Wrap)
        } else if ascii_eq(obj, c"clip") {
            Some(IndexMode::Clip)
        } else {
            None
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum OrderOpt {
    C,
    F,
    K,
    A,
}

/// Whether a copy in `order` is in Fortran order, as NumPy decides it. `cur` is [`memory_order`].
fn fortran_out(order: OrderOpt, flags: c_int, cur: Option<c_int>) -> bool {
    match order {
        OrderOpt::C => false,
        OrderOpt::F => true,
        OrderOpt::A => flags & NPY_ARRAY_F_CONTIGUOUS != 0 && flags & NPY_ARRAY_C_CONTIGUOUS == 0,
        OrderOpt::K => cur == Some(NPY_ARRAY_F_CONTIGUOUS),
    }
}

/// Whether an array with `flags` already is in `order`, so that it need not be copied.
fn in_order(order: OrderOpt, flags: c_int) -> bool {
    match order {
        OrderOpt::C => flags & NPY_ARRAY_C_CONTIGUOUS != 0,
        OrderOpt::F => flags & NPY_ARRAY_F_CONTIGUOUS != 0,
        OrderOpt::A | OrderOpt::K => true,
    }
}

unsafe fn parse_order_full(obj: *mut PyObject, default: OrderOpt) -> Option<OrderOpt> {
    unsafe {
        if obj.is_null() {
            return Some(default);
        }
        if ascii_eq(obj, c"C") || ascii_eq(obj, c"c") {
            Some(OrderOpt::C)
        } else if ascii_eq(obj, c"F") || ascii_eq(obj, c"f") {
            Some(OrderOpt::F)
        } else if ascii_eq(obj, c"K") || ascii_eq(obj, c"k") {
            Some(OrderOpt::K)
        } else if ascii_eq(obj, c"A") || ascii_eq(obj, c"a") {
            Some(OrderOpt::A)
        } else {
            None
        }
    }
}

unsafe fn read_line_vals(
    src: *const u8,
    step_elems: isize,
    len: usize,
    kind: Kind,
    out: &mut [Val],
) {
    macro_rules! read_arm {
        ($t:ty, $wrap:expr) => {{
            let p = src.cast::<$t>();
            for (i, slot) in out.iter_mut().enumerate().take(len) {
                *slot = $wrap(unsafe { *p.offset(i as isize * step_elems) });
            }
        }};
    }
    match kind {
        Kind::Bool => read_arm!(RawBool, |v: RawBool| Val::U(bool::from(v) as u64)),
        Kind::I8 => read_arm!(i8, |v| Val::I(v as i64)),
        Kind::I16 => read_arm!(i16, |v| Val::I(v as i64)),
        Kind::I32 => read_arm!(i32, |v| Val::I(v as i64)),
        Kind::I64 => read_arm!(i64, Val::I),
        Kind::U8 => read_arm!(u8, |v| Val::U(v as u64)),
        Kind::U16 => read_arm!(u16, |v| Val::U(v as u64)),
        Kind::U32 => read_arm!(u32, |v| Val::U(v as u64)),
        Kind::U64 => read_arm!(u64, Val::U),
        Kind::F32 => read_arm!(f32, Val::F32),
        Kind::F64 => read_arm!(f64, Val::F64),
    }
}

fn float_to_int_bounds(kind: Kind) -> Option<(f64, f64)> {
    use Kind::*;
    Some(match kind {
        Bool => return None,
        I8 => (i8::MIN as f64, i8::MAX as f64),
        I16 => (i16::MIN as f64, i16::MAX as f64),
        I32 => (i32::MIN as f64, i32::MAX as f64),
        I64 => (i64::MIN as f64, 9223372036854774784.0),
        U8 => (0.0, u8::MAX as f64),
        U16 => (0.0, u16::MAX as f64),
        U32 => (0.0, u32::MAX as f64),
        U64 => (0.0, 18446744073709549568.0),
        F32 | F64 => return None,
    })
}

fn val_to_target(v: Val, dst_kind: Kind) -> Option<Val> {
    if dst_kind == Kind::Bool {
        let b = match v {
            Val::I(x) => x != 0,
            Val::U(x) => x != 0,
            Val::F32(x) => x != 0.0,
            Val::F64(x) => x != 0.0,
        };
        return Some(Val::U(b as u64));
    }
    if !dst_kind.is_float() {
        if let Some((lo, hi)) = float_to_int_bounds(dst_kind) {
            let f = match v {
                Val::F32(x) => x as f64,
                Val::F64(x) => x,
                _ => return Some(v),
            };
            if !f.is_finite() || f < lo || f > hi {
                return None; // NaN/Inf/out-of-range float->int delegates to NumPy
            }
            let trunc = f.trunc();
            return Some(
                if matches!(dst_kind, Kind::I8 | Kind::I16 | Kind::I32 | Kind::I64) {
                    Val::I(trunc as i64)
                } else {
                    Val::U(trunc as u64)
                },
            );
        }
        return Some(v);
    }
    if dst_kind == Kind::F32 {
        let f = match v {
            Val::I(x) => x as f32,
            Val::U(x) => x as f32,
            Val::F32(x) => x,
            Val::F64(x) => x as f32,
        };
        Some(Val::F32(f))
    } else {
        let f = match v {
            Val::I(x) => x as f64,
            Val::U(x) => x as f64,
            Val::F32(x) => x as f64,
            Val::F64(x) => x,
        };
        Some(Val::F64(f))
    }
}

unsafe fn write_line_vals(
    vals: &[Val],
    dst: *mut u8,
    step_elems: isize,
    kind: Kind,
    mask: Option<(*const RawBool, isize)>,
) -> bool {
    let mut converted = [Val::U(0); 256];
    for (i, &v) in vals.iter().enumerate() {
        let Some(c) = val_to_target(v, kind) else {
            return false;
        };
        converted[i] = c;
    }
    macro_rules! write_int {
        ($t:ty) => {{
            let p = dst.cast::<$t>();
            for (i, &v) in converted.iter().enumerate().take(vals.len()) {
                if let Some((mp, ms)) = mask
                    && !bool::from(unsafe { *mp.offset(i as isize * ms) })
                {
                    continue;
                }
                let out_v = match v {
                    Val::I(x) => x as $t,
                    Val::U(x) => x as $t,
                    _ => return false,
                };
                unsafe { *p.offset(i as isize * step_elems) = out_v };
            }
        }};
    }
    match kind {
        Kind::Bool => {
            let p = dst.cast::<RawBool>();
            for (i, &v) in converted.iter().enumerate().take(vals.len()) {
                if let Some((mp, ms)) = mask
                    && !bool::from(unsafe { *mp.offset(i as isize * ms) })
                {
                    continue;
                }
                let b = match v {
                    Val::U(x) => x != 0,
                    Val::I(x) => x != 0,
                    Val::F32(x) => x != 0.0,
                    Val::F64(x) => x != 0.0,
                };
                unsafe { *p.offset(i as isize * step_elems) = RawBool::from(b) };
            }
        }
        Kind::I8 => write_int!(i8),
        Kind::I16 => write_int!(i16),
        Kind::I32 => write_int!(i32),
        Kind::I64 => write_int!(i64),
        Kind::U8 => write_int!(u8),
        Kind::U16 => write_int!(u16),
        Kind::U32 => write_int!(u32),
        Kind::U64 => write_int!(u64),
        Kind::F32 => {
            let p = dst.cast::<f32>();
            for (i, &v) in converted.iter().enumerate().take(vals.len()) {
                if let Some((mp, ms)) = mask
                    && !bool::from(unsafe { *mp.offset(i as isize * ms) })
                {
                    continue;
                }
                let f = match v {
                    Val::F32(x) => x,
                    Val::F64(x) => x as f32,
                    Val::I(x) => x as f32,
                    Val::U(x) => x as f32,
                };
                unsafe { *p.offset(i as isize * step_elems) = f };
            }
        }
        Kind::F64 => {
            let p = dst.cast::<f64>();
            for (i, &v) in converted.iter().enumerate().take(vals.len()) {
                if let Some((mp, ms)) = mask
                    && !bool::from(unsafe { *mp.offset(i as isize * ms) })
                {
                    continue;
                }
                let f = match v {
                    Val::F64(x) => x,
                    Val::F32(x) => x as f64,
                    Val::I(x) => x as f64,
                    Val::U(x) => x as f64,
                };
                unsafe { *p.offset(i as isize * step_elems) = f };
            }
        }
    }
    true
}

/// Copies and casts strided `src` into strided `dst` with optional boolean `where_mask`.
unsafe fn cast_strided(
    shape: &[usize],
    src: (*const u8, &[isize], Kind),
    dst: (*mut u8, &[isize], Kind),
    where_mask: Option<(*const RawBool, &[isize])>,
) -> bool {
    if shape.contains(&0) {
        return true;
    }
    if src.2 == dst.2 && where_mask.is_none() {
        unsafe {
            copy_strided_to(shape, (src.0, src.1), (dst.0, dst.1), src.2.size());
        }
        return true;
    }
    let ndim = shape.len();
    if ndim == 0 {
        let mut buf = [Val::U(0); 1];
        unsafe {
            read_line_vals(src.0, 0, 1, src.2, &mut buf);
            let m = where_mask.map(|w| (w.0, 0));
            return write_line_vals(&buf, dst.0, 0, dst.2, m);
        }
    }
    let last_n = shape[ndim - 1];
    let s_last = src.1[ndim - 1];
    let d_last = dst.1[ndim - 1];
    let src_sz = src.2.size() as isize;
    let dst_sz = dst.2.size() as isize;
    let mut ok = true;
    if let Some((mp, ms)) = where_mask {
        let m_last = ms[ndim - 1];
        raw::lines(shape, [src.1, dst.1, ms], |_, at| unsafe {
            if !ok {
                return;
            }
            let mut sp = src.0.offset(at[0] * src_sz);
            let mut dp = dst.0.offset(at[1] * dst_sz);
            let mut wp = mp.offset(at[2]);
            let mut rem = last_n;
            let mut buf = [Val::U(0); 256];
            while rem > 0 {
                let chunk = rem.min(256);
                read_line_vals(sp, s_last, chunk, src.2, &mut buf[..chunk]);
                if !write_line_vals(&buf[..chunk], dp, d_last, dst.2, Some((wp, m_last))) {
                    ok = false;
                    return;
                }
                sp = sp.offset(chunk as isize * s_last * src_sz);
                dp = dp.offset(chunk as isize * d_last * dst_sz);
                wp = wp.offset(chunk as isize * m_last);
                rem -= chunk;
            }
        });
    } else {
        raw::lines(shape, [src.1, dst.1], |_, at| unsafe {
            if !ok {
                return;
            }
            let mut sp = src.0.offset(at[0] * src_sz);
            let mut dp = dst.0.offset(at[1] * dst_sz);
            let mut rem = last_n;
            let mut buf = [Val::U(0); 256];
            while rem > 0 {
                let chunk = rem.min(256);
                read_line_vals(sp, s_last, chunk, src.2, &mut buf[..chunk]);
                if !write_line_vals(&buf[..chunk], dp, d_last, dst.2, None) {
                    ok = false;
                    return;
                }
                sp = sp.offset(chunk as isize * s_last * src_sz);
                dp = dp.offset(chunk as isize * d_last * dst_sz);
                rem -= chunk;
            }
        });
    }
    ok
}

/// Converts any scalar PyObject/Operand to exact bytes for `target_kind`, checking cast safety.
unsafe fn scalar_bytes(
    py: Python<'_>,
    t: &Types,
    obj: *mut PyObject,
    target_kind: Kind,
) -> Option<[u8; 8]> {
    let mut op = unsafe { Operand::new(py, t, obj)? };
    if op.ndim != 0 {
        return None;
    }
    if op.weight != Weight::Typed {
        op.settle(target_kind)?;
    }
    let mut out = [0u8; 8];
    let ok = unsafe {
        cast_strided(
            &[],
            (op.data(), &[], op.kind),
            (out.as_mut_ptr(), &[], target_kind),
            None,
        )
    };
    ok.then_some(out)
}

unsafe fn seq_len(obj: *mut PyObject) -> Option<(bool, usize)> {
    unsafe {
        if ffi::PyTuple_CheckExact(obj) != 0 {
            Some((true, ffi::PyTuple_Size(obj) as usize))
        } else if ffi::PyList_CheckExact(obj) != 0 {
            Some((false, ffi::PyList_Size(obj) as usize))
        } else {
            None
        }
    }
}

unsafe fn seq_item(obj: *mut PyObject, is_tup: bool, idx: usize) -> *mut PyObject {
    unsafe {
        if is_tup {
            ffi::PyTuple_GetItem(obj, idx as isize)
        } else {
            ffi::PyList_GetItem(obj, idx as isize)
        }
    }
}

unsafe fn parse_pairs(obj: *mut PyObject, ndim: usize) -> Option<Vec<(usize, usize)>> {
    unsafe {
        if let Some(v) = integer(obj) {
            let u = usize::try_from(v).ok()?;
            return Some(vec![(u, u); ndim]);
        }
        let (is_tup, len) = seq_len(obj)?;
        if len == 0 {
            return None;
        }
        let first = seq_item(obj, is_tup, 0);
        if seq_len(first).is_none() {
            // Flat `(b,)` or `(b, a)` applied to all axes.
            return match len {
                1 => {
                    let u = usize::try_from(integer(first)?).ok()?;
                    Some(vec![(u, u); ndim])
                }
                2 => {
                    let b = usize::try_from(integer(first)?).ok()?;
                    let a = usize::try_from(integer(seq_item(obj, is_tup, 1))?).ok()?;
                    Some(vec![(b, a); ndim])
                }
                _ => None,
            };
        }
        let mut out = Vec::with_capacity(ndim);
        if len == 1 {
            let pair = parse_pair_elem(first)?;
            out.resize(ndim, pair);
            return Some(out);
        }
        if len != ndim {
            return None;
        }
        for i in 0..len {
            out.push(parse_pair_elem(seq_item(obj, is_tup, i))?);
        }
        Some(out)
    }
}

unsafe fn parse_pair_elem(obj: *mut PyObject) -> Option<(usize, usize)> {
    unsafe {
        if let Some(v) = integer(obj) {
            let u = usize::try_from(v).ok()?;
            return Some((u, u));
        }
        let (is_tup, len) = seq_len(obj)?;
        match len {
            1 => {
                let u = usize::try_from(integer(seq_item(obj, is_tup, 0))?).ok()?;
                Some((u, u))
            }
            2 => {
                let b = usize::try_from(integer(seq_item(obj, is_tup, 0))?).ok()?;
                let a = usize::try_from(integer(seq_item(obj, is_tup, 1))?).ok()?;
                Some((b, a))
            }
            _ => None,
        }
    }
}

unsafe fn parse_const_pairs(
    py: Python<'_>,
    t: &Types,
    obj: *mut PyObject,
    ndim: usize,
    kind: Kind,
) -> Option<Vec<([u8; 8], [u8; 8])>> {
    unsafe {
        if obj.is_null() {
            return Some(vec![([0; 8], [0; 8]); ndim]);
        }
        if let Some(b) = scalar_bytes(py, t, obj, kind) {
            return Some(vec![(b, b); ndim]);
        }
        let (is_tup, len) = seq_len(obj)?;
        if len == 0 {
            return None;
        }
        let first = seq_item(obj, is_tup, 0);
        if seq_len(first).is_none() {
            return match len {
                1 => {
                    let b = scalar_bytes(py, t, first, kind)?;
                    Some(vec![(b, b); ndim])
                }
                2 => {
                    let b = scalar_bytes(py, t, first, kind)?;
                    let a = scalar_bytes(py, t, seq_item(obj, is_tup, 1), kind)?;
                    Some(vec![(b, a); ndim])
                }
                _ => None,
            };
        }
        let mut out = Vec::with_capacity(ndim);
        if len == 1 {
            let pair = parse_const_pair_elem(py, t, first, kind)?;
            out.resize(ndim, pair);
            return Some(out);
        }
        if len != ndim {
            return None;
        }
        for i in 0..len {
            out.push(parse_const_pair_elem(
                py,
                t,
                seq_item(obj, is_tup, i),
                kind,
            )?);
        }
        Some(out)
    }
}

unsafe fn parse_const_pair_elem(
    py: Python<'_>,
    t: &Types,
    obj: *mut PyObject,
    kind: Kind,
) -> Option<([u8; 8], [u8; 8])> {
    unsafe {
        if let Some(b) = scalar_bytes(py, t, obj, kind) {
            return Some((b, b));
        }
        let (is_tup, len) = seq_len(obj)?;
        match len {
            1 => {
                let b = scalar_bytes(py, t, seq_item(obj, is_tup, 0), kind)?;
                Some((b, b))
            }
            2 => {
                let b = scalar_bytes(py, t, seq_item(obj, is_tup, 0), kind)?;
                let a = scalar_bytes(py, t, seq_item(obj, is_tup, 1), kind)?;
                Some((b, a))
            }
            _ => None,
        }
    }
}

unsafe fn copy_operand_into_c(op: &Operand, dst: *mut u8, target_kind: Kind) -> bool {
    let shape = op.shape();
    let es = op.elements(shape);
    let mut dst_strides = [0isize; MAX_NDIM];
    let mut step = 1isize;
    for d in (0..op.ndim).rev() {
        dst_strides[d] = step;
        step *= shape[d] as isize;
    }
    unsafe {
        cast_strided(
            shape,
            (op.data(), &es[..op.ndim], op.kind),
            (dst, &dst_strides[..op.ndim], target_kind),
            None,
        )
    }
}

/// An array in Fortran order and not in C order: NumPy keeps that order in `insert` and `delete`.
unsafe fn fortran_only(t: &Types, obj: *mut PyObject) -> bool {
    let both = NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_F_CONTIGUOUS;
    unsafe { fields(t, obj).is_some_and(|f| f.flags & both == NPY_ARRAY_F_CONTIGUOUS) }
}

fn c_elem_strides(shape: &[usize]) -> Vec<isize> {
    let mut s = vec![0isize; shape.len()];
    let mut step = 1isize;
    for i in (0..shape.len()).rev() {
        s[i] = step;
        step *= shape[i] as isize;
    }
    s
}

/// Checks whether a writable target array has no flags blocking mutation and does not overlap `other`.
unsafe fn writable_non_overlapping(
    t: &Types,
    dst_obj: *mut PyObject,
    dst: &Operand,
    others: &[&Operand],
) -> bool {
    let Some(f) = (unsafe { fields(t, dst_obj) }) else {
        return false;
    };
    if f.flags & (NPY_ARRAY_WRITEABLE | WARN_ON_WRITE) != NPY_ARRAY_WRITEABLE {
        return false;
    }
    if (0..dst.ndim).any(|i| dst.shape[i] > 1 && dst.strides[i] == 0) {
        return false;
    }
    let (dlo, dhi) = dst.extent();
    for other in others {
        let (olo, ohi) = other.extent();
        if olo < dhi && dlo < ohi {
            return false;
        }
    }
    true
}

// =========================================================================
// 1. Editing & Copying (11 functions/methods)
// =========================================================================

unsafe fn pad_mode(mode_o: *mut PyObject) -> Option<PadMode> {
    unsafe {
        Some(if mode_o.is_null() || ascii_eq(mode_o, c"constant") {
            PadMode::Constant
        } else if ascii_eq(mode_o, c"edge") {
            PadMode::Edge
        } else if ascii_eq(mode_o, c"reflect") {
            PadMode::Reflect
        } else if ascii_eq(mode_o, c"symmetric") {
            PadMode::Symmetric
        } else if ascii_eq(mode_o, c"wrap") {
            PadMode::Wrap
        } else {
            return None;
        })
    }
}

pub unsafe fn pad(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let [arr_o, width_o, mode_o] = arguments([c"array", c"pad_width", c"mode"], 3, args, named)
            .or_else(|| {
                if args.len() < 2 {
                    return None;
                }
                let mut mode_o = null_mut();
                for &(k, v) in named {
                    if ascii_eq(k, c"mode") {
                        mode_o = v;
                    } else if !ascii_eq(k, c"constant_values") {
                        return None;
                    }
                }
                Some([args[0], args[1], mode_o])
            })?;
        let mut const_o = null_mut();
        for &(k, v) in named {
            if ascii_eq(k, c"constant_values") {
                const_o = v;
            } else if !ascii_eq(k, c"mode") && !ascii_eq(k, c"array") && !ascii_eq(k, c"pad_width")
            {
                return None;
            }
        }
        if arr_o.is_null() || width_o.is_null() {
            return None;
        }
        let mode = pad_mode(mode_o)?;
        if !const_o.is_null() && mode != PadMode::Constant {
            return None;
        }
        if t.native
            && let Some(r) = pad_native(py, arr_o, width_o, mode, const_o)
        {
            return Some(r);
        }
        let mut arena = Arena::default();
        let a = arena.get(py, t, arr_o)?;
        if a.ndim == 0 {
            return None;
        }
        let widths = parse_pairs(width_o, a.ndim)?;
        let consts = if mode == PadMode::Constant {
            parse_const_pairs(py, t, const_o, a.ndim, a.kind)?
        } else {
            vec![([0; 8], [0; 8]); a.ndim]
        };
        let mut out_shape = Vec::with_capacity(a.ndim);
        for (ax, &dim) in a.shape().iter().enumerate() {
            let w = widths[ax].0.checked_add(dim)?.checked_add(widths[ax].1)?;
            out_shape.push(w);
        }
        let new = new_array(py, t, a.type_num, &out_shape, 0);
        if !new.is_null() {
            let (dst, _) = target::<u8>(new);
            let sa = a.elements(a.shape());
            let ptrs: Vec<(*const u8, *const u8)> = consts
                .iter()
                .map(|(b, af)| (b.as_ptr(), af.as_ptr()))
                .collect();
            pad_raw(
                a.shape(),
                a.data(),
                &sa[..a.ndim],
                &widths,
                &out_shape,
                dst,
                mode,
                &ptrs,
                a.kind.size(),
            );
        }
        Some(new)
    }
}

pub unsafe fn append(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let [arr_o, vals_o, axis_o] = arguments([c"arr", c"values", c"axis"], 3, args, named)?;
        if arr_o.is_null() || vals_o.is_null() {
            return None;
        }
        if t.native
            && let Some(r) = append_native(py, arr_o, vals_o, axis_o)
        {
            return Some(r);
        }
        let mut arena = Arena::default();
        let a = arena.get(py, t, arr_o)?;
        let v = arena.get(py, t, vals_o)?;
        let ops = [a, v];
        let (out_kind, out_type) = common(Op::Add, &ops)?;
        let [mut a, mut v] = ops;
        if none_is_null(axis_o).is_null() {
            a.flatten();
            v.flatten();
            let na = a.shape[0];
            let nv = v.shape[0];
            let total = na.checked_add(nv)?;
            let new = new_array(py, t, out_type, &[total], 0);
            if !new.is_null() {
                let (dst, _) = target::<u8>(new);
                let esize = out_kind.size();
                if !copy_operand_into_c(&a, dst, out_kind)
                    || !copy_operand_into_c(&v, dst.add(na * esize), out_kind)
                {
                    ffi::Py_DECREF(new);
                    return None;
                }
            }
            return Some(new);
        }
        let ax = position(integer(axis_o)?, a.ndim)?;
        if a.ndim != v.ndim {
            return None;
        }
        for d in 0..a.ndim {
            if d != ax && a.shape[d] != v.shape[d] {
                return None;
            }
        }
        let mut out_shape = a.shape().to_vec();
        out_shape[ax] = out_shape[ax].checked_add(v.shape[ax])?;
        let new = new_array(py, t, out_type, &out_shape, 0);
        if !new.is_null() && !out_shape.contains(&0) {
            let (dst, _) = target::<u8>(new);
            let out_es = c_elem_strides(&out_shape);
            let sa = a.elements(a.shape());
            let sv = v.elements(v.shape());
            let ok_a = cast_strided(
                a.shape(),
                (a.data(), &sa[..a.ndim], a.kind),
                (dst, &out_es, out_kind),
                None,
            );
            let offset_v = (a.shape[ax] as isize * out_es[ax]) * out_kind.size() as isize;
            let ok_v = ok_a
                && cast_strided(
                    v.shape(),
                    (v.data(), &sv[..v.ndim], v.kind),
                    (dst.offset(offset_v), &out_es, out_kind),
                    None,
                );
            if !ok_v {
                ffi::Py_DECREF(new);
                return None;
            }
        }
        Some(new)
    }
}

/// Resolves `obj` (`int`, `slice`, `bool` mask, or integer sequence/array) into element indices along `dim`.
unsafe fn parse_axis_selector(
    t: &Types,
    obj: *mut PyObject,
    dim: usize,
    allow_end: bool,
) -> Option<(Vec<usize>, bool)> {
    unsafe {
        if let Some(i) = integer(obj) {
            let limit = dim + usize::from(allow_end);
            let pos = if i < 0 {
                let adj = i + dim as i64;
                usize::try_from(adj).ok()?
            } else {
                usize::try_from(i).ok()?
            };
            if pos >= limit {
                return None;
            }
            return Some((vec![pos], true));
        }
        if ffi::PySlice_Check(obj) != 0 {
            let (mut start, mut stop, mut step) = (0isize, 0isize, 0isize);
            if ffi::PySlice_Unpack(obj, &mut start, &mut stop, &mut step) < 0 {
                ffi::PyErr_Clear();
                return None;
            }
            let len = ffi::PySlice_AdjustIndices(dim as isize, &mut start, &mut stop, step);
            let mut out = Vec::with_capacity(len as usize);
            let mut cur = start;
            for _ in 0..len {
                out.push(cur as usize);
                cur += step;
            }
            return Some((out, false));
        }
        if let Some(f) = fields(t, obj) {
            let mut op = Operand::from_array(f)?;
            if op.ndim == 0 && op.kind != Kind::Bool && !op.kind.is_float() {
                let tmp = ffi::PyNumber_Long(obj);
                let res = parse_axis_selector(t, tmp, dim, allow_end);
                ffi::Py_XDECREF(tmp);
                return res;
            }
            if op.ndim != 1 {
                return None;
            }
            if op.kind == Kind::Bool {
                if op.shape[0] != dim {
                    return None;
                }
                let st = op.elements(op.shape());
                let mut out = Vec::new();
                for k in 0..dim {
                    if bool::from(*op.data().cast::<RawBool>().offset(k as isize * st[0])) {
                        out.push(k);
                    }
                }
                return Some((out, false));
            }
            if op.kind.is_float() || op.kind == Kind::U64 {
                return None;
            }
            op.convert(Kind::I64);
            let st = op.elements(op.shape());
            let limit = dim + usize::from(allow_end);
            let mut out = Vec::with_capacity(op.shape[0]);
            for k in 0..op.shape[0] {
                let mut v = *op.data().cast::<i64>().offset(k as isize * st[0]);
                if v < 0 {
                    v += dim as i64;
                }
                if v < 0 || v as usize >= limit {
                    return None;
                }
                out.push(v as usize);
            }
            return Some((out, false));
        }
        let (is_tup, len) = seq_len(obj)?;
        let mut out = Vec::with_capacity(len);
        let limit = dim + usize::from(allow_end);
        for k in 0..len {
            let item = seq_item(obj, is_tup, k);
            if ffi::PyBool_Check(item) != 0 {
                if len != dim {
                    return None;
                }
                if item == ffi::Py_True() {
                    out.push(k);
                }
            } else {
                let mut v = integer(item)?;
                if v < 0 {
                    v += dim as i64;
                }
                if v < 0 || v as usize >= limit {
                    return None;
                }
                out.push(v as usize);
            }
        }
        Some((out, false))
    }
}

pub unsafe fn delete(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let [arr_o, obj_o, axis_o] = arguments([c"arr", c"obj", c"axis"], 3, args, named)?;
        if arr_o.is_null() || obj_o.is_null() {
            return None;
        }
        if t.native
            && let Some(r) = delete_native(py, t, arr_o, obj_o, axis_o)
        {
            return Some(r);
        }
        let mut arena = Arena::default();
        let mut a = arena.get(py, t, arr_o)?;
        let mut ax = if none_is_null(axis_o).is_null() {
            a.flatten();
            0
        } else {
            position(integer(axis_o)?, a.ndim)?
        };
        let dim = a.shape[ax];
        let (drop_indices, _) = parse_axis_selector(t, obj_o, dim, false)?;
        let mut keep = vec![true; dim];
        for i in drop_indices {
            keep[i] = false;
        }
        let positions: Vec<usize> = keep
            .iter()
            .enumerate()
            .filter_map(|(i, &k)| k.then_some(i))
            .collect();
        let mut out_shape = a.shape().to_vec();
        out_shape[ax] = positions.len();
        let fortran = fortran_only(t, arr_o);
        let new = new_array(py, t, a.type_num, &out_shape, fortran as c_int);
        if !new.is_null() && !out_shape.contains(&0) {
            let (dst, _) = target::<u8>(new);
            let mut sa = a.elements(a.shape());
            if fortran {
                // Fortran order is row-major order of the reversed axes.
                a.shape[..a.ndim].reverse();
                sa[..a.ndim].reverse();
                ax = a.ndim - 1 - ax;
            }
            if a.ndim == 1 {
                let sz = a.kind.size();
                for (di, &si) in positions.iter().enumerate() {
                    dst.add(di * sz).copy_from_nonoverlapping(
                        a.data().offset(si as isize * sa[0] * sz as isize),
                        sz,
                    );
                }
            } else {
                with_type!(a.kind, T => raw::take::<T>(
                    a.shape(),
                    ax,
                    (a.data().cast(), &sa[..a.ndim]),
                    &positions,
                    dst.cast(),
                ));
            }
        }
        Some(new)
    }
}

pub unsafe fn insert(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let [arr_o, obj_o, vals_o, axis_o] =
            arguments([c"arr", c"obj", c"values", c"axis"], 4, args, named)?;
        if arr_o.is_null() || obj_o.is_null() || vals_o.is_null() {
            return None;
        }
        if t.native
            && let Some(r) = insert_native(py, t, arr_o, obj_o, vals_o, axis_o)
        {
            return Some(r);
        }
        let mut arena = Arena::default();
        let mut a = arena.get(py, t, arr_o)?;
        let ax_none = none_is_null(axis_o).is_null();
        let ax = if ax_none {
            a.flatten();
            0
        } else {
            position(integer(axis_o)?, a.ndim)?
        };
        let dim = a.shape[ax];
        let (indices, is_scalar_obj) = parse_axis_selector(t, obj_o, dim, true)?;
        let mut v = arena.get(py, t, vals_o)?;
        if v.weight != Weight::Typed {
            v.settle(a.kind)?;
        }
        if v.kind != a.kind {
            return None; // keep exact promotion / NumPy coercion rules on mismatched dtypes
        }
        if is_scalar_obj {
            // NumPy gives `values` the array's ndim and then moves its first axis to `ax`.
            let k = a.ndim.checked_sub(v.ndim)?;
            v.shape.copy_within(..v.ndim, k);
            v.strides.copy_within(..v.ndim, k);
            v.shape[..k].fill(1);
            v.strides[..k].fill(0);
            v.ndim = a.ndim;
            v.shape[..=ax].rotate_left(1);
            v.strides[..=ax].rotate_left(1);
        }
        // Handle clean 1D and single/sequence slice inserts with exact NumPy shapes.
        if !is_scalar_obj && indices.windows(2).any(|w| w[0] > w[1]) {
            return None; // unsorted duplicate scatter ordering delegated cleanly
        }
        let ins_len = if is_scalar_obj {
            v.shape[ax]
        } else {
            indices.len()
        };
        let out_dim = dim.checked_add(ins_len)?;
        let mut out_shape = a.shape().to_vec();
        out_shape[ax] = out_dim;
        // Validate / prepare source values in target layout.
        let mut val_shape = out_shape.clone();
        val_shape[ax] = ins_len;
        let v_ok = (!ax_none && is_scalar_obj && v.ndim == a.ndim && v.shape[ax] == ins_len)
            || v.ndim == 0
            || (is_scalar_obj && !ax_none)
            || (!is_scalar_obj && !ax_none && v.ndim <= a.ndim)
            || (ax_none && v.ndim == 1 && v.shape[0] == ins_len);
        if !v_ok {
            return None;
        }
        let v_for_broadcast = v;
        let Ok(v_strides) = broadcast_strides(
            v_for_broadcast.shape(),
            &v_for_broadcast.elements(v_for_broadcast.shape())[..v_for_broadcast.ndim],
            &val_shape,
        ) else {
            return None;
        };
        let fortran = !ax_none && fortran_only(t, arr_o);
        let new = new_array(py, t, a.type_num, &out_shape, fortran as c_int);
        if !new.is_null() && !out_shape.contains(&0) {
            let (dst, _) = target::<u8>(new);
            let out_es = if fortran {
                let mut reversed = out_shape.clone();
                reversed.reverse();
                let mut es = c_elem_strides(&reversed);
                es.reverse();
                es
            } else {
                c_elem_strides(&out_shape)
            };
            let sa = a.elements(a.shape());
            let sz = a.kind.size();
            let mut order_src = Vec::with_capacity(out_dim);
            if is_scalar_obj {
                let at = indices[0];
                for i in 0..at {
                    order_src.push((true, i));
                }
                for j in 0..ins_len {
                    order_src.push((false, j));
                }
                for i in at..dim {
                    order_src.push((true, i));
                }
            } else {
                let mut cur_v = 0usize;
                for i in 0..=dim {
                    while cur_v < indices.len() && indices[cur_v] == i {
                        order_src.push((false, cur_v));
                        cur_v += 1;
                    }
                    if i < dim {
                        order_src.push((true, i));
                    }
                }
            }
            // Copy slice-by-slice along `ax`.
            let mut slice_shape = out_shape.clone();
            slice_shape[ax] = 1;
            let dst_slice_st = out_es.clone();
            let mut a_slice_st = sa[..a.ndim].to_vec();
            a_slice_st[ax] = 0;
            let mut v_slice_st = v_strides[..out_shape.len()].to_vec();
            v_slice_st[ax] = 0;
            for (dst_i, (from_a, src_i)) in order_src.into_iter().enumerate() {
                let dp = dst.offset(dst_i as isize * out_es[ax] * sz as isize);
                if from_a {
                    let sp = a.data().offset(src_i as isize * sa[ax] * sz as isize);
                    copy_strided_to(&slice_shape, (sp, &a_slice_st), (dp, &dst_slice_st), sz);
                } else {
                    let sp = v_for_broadcast
                        .data()
                        .offset(src_i as isize * v_strides[ax] * sz as isize);
                    copy_strided_to(&slice_shape, (sp, &v_slice_st), (dp, &dst_slice_st), sz);
                }
            }
        }
        Some(new)
    }
}

pub unsafe fn resize(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let [a_o, sh_o] = arguments([c"a", c"new_shape"], 2, args, named)?;
        if a_o.is_null() || sh_o.is_null() {
            return None;
        }
        if t.native
            && let Some(r) = resize_native(py, a_o, sh_o)
        {
            return Some(r);
        }
        let mut arena = Arena::default();
        let a = arena.get(py, t, a_o)?;
        let out_shape = if let Some(n) = integer(sh_o) {
            vec![usize::try_from(n).ok()?]
        } else {
            let (is_tup, len) = seq_len(sh_o)?;
            if len == 0 || len > MAX_NDIM {
                return None;
            }
            let mut s = Vec::with_capacity(len);
            for i in 0..len {
                s.push(usize::try_from(integer(seq_item(sh_o, is_tup, i))?).ok()?);
            }
            s
        };
        let dst_len = out_shape
            .iter()
            .try_fold(1usize, |x, &y| x.checked_mul(y))?;
        let new = new_array(py, t, a.type_num, &out_shape, 0);
        if !new.is_null() {
            let (dst, _) = target::<u8>(new);
            let sa = a.elements(a.shape());
            resize_raw(
                a.shape(),
                a.data(),
                &sa[..a.ndim],
                dst,
                dst_len,
                a.kind.size(),
            );
        }
        Some(new)
    }
}

pub unsafe fn trim_zeros(
    _py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe {
        let [filt_o, trim_o, axis_o] = arguments([c"filt", c"trim", c"axis"], 3, args, named)?;
        if filt_o.is_null() {
            return None;
        }
        let (front, back) = if trim_o.is_null() {
            (true, true)
        } else if ascii_eq(trim_o, c"f") || ascii_eq(trim_o, c"F") {
            (true, false)
        } else if ascii_eq(trim_o, c"b") || ascii_eq(trim_o, c"B") {
            (false, true)
        } else if ascii_eq(trim_o, c"fb")
            || ascii_eq(trim_o, c"bf")
            || ascii_eq(trim_o, c"FB")
            || ascii_eq(trim_o, c"BF")
        {
            (true, true)
        } else {
            return None;
        };
        if t.native
            && let Some(r) =
                trim_zeros_native(Python::assume_attached(), filt_o, front, back, axis_o)
        {
            return Some(r);
        }
        let (base, mut data, type_num, _, writeable, shape, strides) = raw_info(t, filt_o)?;
        if shape.is_empty() {
            return None;
        }
        let axes: Vec<usize> = if none_is_null(axis_o).is_null() {
            (0..shape.len()).collect()
        } else if let Some(ax) = integer(axis_o) {
            vec![position(ax, shape.len())?]
        } else {
            let (is_tup, len) = seq_len(axis_o)?;
            let mut axv = Vec::with_capacity(len);
            for i in 0..len {
                let ax = position(integer(seq_item(axis_o, is_tup, i))?, shape.len())?;
                if axv.contains(&ax) {
                    return None;
                }
                axv.push(ax);
            }
            axv
        };
        let a = array(t, filt_o)?;
        let sa = a.elements(&shape);
        let bounds = with_type!(a.kind, T => trim_bounds::<T>(
            &shape,
            (a.data().cast(), &sa[..shape.len()]),
            &axes,
            front,
            back,
        ));
        let mut new_shape = Vec::with_capacity(shape.len());
        for (d, &(s, e)) in bounds.iter().enumerate() {
            new_shape.push(e.saturating_sub(s));
            if e > s {
                data = data.offset(s as isize * strides[d]);
            }
        }
        view_from(
            Python::assume_attached(),
            t,
            base,
            type_num,
            &new_shape,
            &strides,
            data,
            writeable,
        )
    }
}

unsafe fn copy_array_core(
    py: Python<'_>,
    t: &Types,
    a_o: *mut PyObject,
    order_o: *mut PyObject,
    default_order: OrderOpt,
) -> Output {
    unsafe {
        let opt = parse_order_full(order_o, default_order)?;
        if t.native
            && let Some(r) = copy_native(py, a_o, opt)
        {
            return Some(r);
        }
        let a = array(t, a_o)?;
        if a.ndim == 0 {
            return None;
        }
        let shape = a.shape();
        let es = a.elements(shape);
        let cur = memory_order(shape, &[&es[..a.ndim]]);
        let flags = fields(t, a_o).map_or(0, |f| f.flags);
        let f_out = fortran_out(opt, flags, cur);
        if opt == OrderOpt::K && cur.is_none() {
            // Non-contiguous multi-axis `'K'` preserves axis-permutation order in NumPy.
            return None;
        }
        let flags = if f_out { NPY_ARRAY_F_CONTIGUOUS } else { 0 };
        let new = new_array(py, t, a.type_num, shape, flags);
        if !new.is_null() && !shape.contains(&0) {
            let (dst, _) = target::<u8>(new);
            if f_out {
                copy_strided_f(shape, a.data(), &es[..a.ndim], dst, a.kind.size());
            } else {
                copy_strided_c(shape, a.data(), &es[..a.ndim], dst, a.kind.size());
            }
        }
        Some(new)
    }
}

pub unsafe fn copy(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let [a_o, order_o, subok_o] = arguments([c"a", c"order", c"subok"], 3, args, named)?;
        if a_o.is_null() {
            return None;
        }
        if !subok_o.is_null() {
            let _ = flag(subok_o)?;
        }
        copy_array_core(py, t, a_o, order_o, OrderOpt::K)
    }
}

pub unsafe fn ndarray_copy(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe {
        let [a_o, order_o] = arguments([c"self", c"order"], 2, args, named)?;
        if a_o.is_null() {
            return None;
        }
        copy_array_core(py, t, a_o, order_o, OrderOpt::C)
    }
}

pub unsafe fn copyto(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let [dst_o, src_o, casting_o, where_o] =
            arguments([c"dst", c"src", c"casting", c"where"], 4, args, named)?;
        if dst_o.is_null() || src_o.is_null() {
            return None;
        }
        let casting = parse_casting(casting_o, Casting::SameKind)?;
        if t.native
            && let Some(r) = copyto_native(py, dst_o, src_o, casting, where_o)
        {
            return Some(r);
        }
        let mut arena = Arena::default();
        let dst = array(t, dst_o)?;
        let src = arena.get(py, t, src_o)?;
        if !can_cast(src.kind, dst.kind, casting) {
            return None;
        }
        let dst_shape = dst.shape();
        let src_es = src.elements(src.shape());
        let Ok(src_st) = broadcast_strides(src.shape(), &src_es[..src.ndim], dst_shape) else {
            return None;
        };
        let mask_op = if where_o.is_null() {
            None
        } else {
            let m = arena.get(py, t, where_o)?;
            if m.kind != Kind::Bool {
                return None;
            }
            Some(m)
        };
        let mut check_ops = vec![&src];
        let mask_st;
        let mask_arg = if let Some(ref m) = mask_op {
            if m.ndim == 0 {
                if !bool::from(*m.data().cast::<RawBool>()) {
                    if !writable_non_overlapping(t, dst_o, &dst, &[]) {
                        return None;
                    }
                    ffi::Py_INCREF(ffi::Py_None());
                    return Some(ffi::Py_None());
                }
                None
            } else {
                check_ops.push(m);
                let mes = m.elements(m.shape());
                let Ok(mst) = broadcast_strides(m.shape(), &mes[..m.ndim], dst_shape) else {
                    return None;
                };
                mask_st = mst;
                Some((m.data().cast::<RawBool>(), &mask_st[..dst_shape.len()]))
            }
        } else {
            None
        };
        if !writable_non_overlapping(t, dst_o, &dst, &check_ops) {
            return None;
        }
        let dst_es = dst.elements(dst_shape);
        let ok = cast_strided(
            dst_shape,
            (src.data(), &src_st[..dst_shape.len()], src.kind),
            (dst.data().cast_mut(), &dst_es[..dst.ndim], dst.kind),
            mask_arg,
        );
        if !ok {
            return None;
        }
        ffi::Py_INCREF(ffi::Py_None());
        Some(ffi::Py_None())
    }
}

pub unsafe fn fill_diagonal(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe {
        let [a_o, val_o, wrap_o] = arguments([c"a", c"val", c"wrap"], 3, args, named)?;
        if a_o.is_null() || val_o.is_null() {
            return None;
        }
        let wrap = if wrap_o.is_null() {
            false
        } else {
            flag(wrap_o)?
        };
        if t.native
            && let Some(r) = fill_diagonal_native(py, a_o, val_o, wrap)
        {
            return Some(r);
        }
        let a = array(t, a_o)?;
        // NumPy raises for these: below 2-D, or above it with unequal lengths.
        if a.ndim < 2 || (a.ndim > 2 && a.shape().windows(2).any(|w| w[0] != w[1])) {
            return None;
        }
        let mut arena = Arena::default();
        let mut v = arena.get(py, t, val_o)?;
        if v.ndim > 1 {
            v.flatten();
        }
        if v.weight != Weight::Typed {
            v.settle(a.kind)?;
        }
        if !writable_non_overlapping(t, a_o, &a, &[&v]) {
            return None;
        }
        let v_len = v.shape().iter().product::<usize>();
        if v_len == 0 {
            return None;
        }
        let mut v_buf = vec![0u8; v_len * a.kind.size()];
        if !copy_operand_into_c(&v, v_buf.as_mut_ptr(), a.kind) {
            return None;
        }
        fill_diagonal_raw(
            a.shape(),
            a.data().cast_mut(),
            &a.strides[..a.ndim],
            v_buf.as_ptr(),
            v_len,
            a.kind.size(),
            wrap,
        );
        ffi::Py_INCREF(ffi::Py_None());
        Some(ffi::Py_None())
    }
}

pub unsafe fn ndarray_fill(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe {
        let [a_o, val_o] = arguments([c"self", c"value"], 2, args, named)?;
        if a_o.is_null() || val_o.is_null() {
            return None;
        }
        if t.native
            && let Some(r) = fill_native(py, a_o, val_o)
        {
            return Some(r);
        }
        let a = array(t, a_o)?;
        let val_bytes = scalar_bytes(py, t, val_o, a.kind)?;
        let f = fields(t, a_o)?;
        if f.flags & (NPY_ARRAY_WRITEABLE | WARN_ON_WRITE) != NPY_ARRAY_WRITEABLE {
            return None;
        }
        let shape = a.shape();
        if !shape.contains(&0) {
            let sz = a.kind.size();
            let es = a.elements(shape);
            if memory_order(shape, &[&es[..a.ndim]]) == Some(0) {
                fill_repeat(
                    a.data().cast_mut(),
                    val_bytes.as_ptr(),
                    shape.iter().product(),
                    sz,
                );
            } else {
                let last_n = shape[a.ndim - 1];
                let step = es[a.ndim - 1] * sz as isize;
                raw::lines(shape, [&es[..a.ndim]], |_, [at]| {
                    let p = a.data().cast_mut().offset(at * sz as isize);
                    for i in 0..last_n {
                        p.offset(i as isize * step)
                            .copy_from_nonoverlapping(val_bytes.as_ptr(), sz);
                    }
                });
            }
        }
        ffi::Py_INCREF(ffi::Py_None());
        Some(ffi::Py_None())
    }
}

// =========================================================================
// 2. Diagonals & Trace (4 functions/methods)
// =========================================================================

pub(crate) unsafe fn diagonal_impl(
    py: Python<'_>,
    t: &Types,
    a_o: *mut PyObject,
    off_o: *mut PyObject,
    ax1_o: *mut PyObject,
    ax2_o: *mut PyObject,
    [default_ax1, default_ax2]: [i64; 2],
) -> Output {
    unsafe {
        let (base, mut data, type_num, _, _, shape, strides) = raw_info(t, a_o)?;
        let ndim = shape.len();
        let offset = if off_o.is_null() {
            0
        } else {
            integer(off_o)? as isize
        };
        let ax1 = position(
            if ax1_o.is_null() {
                default_ax1
            } else {
                integer(ax1_o)?
            },
            ndim,
        )?;
        let ax2 = position(
            if ax2_o.is_null() {
                default_ax2
            } else {
                integer(ax2_o)?
            },
            ndim,
        )?;
        let (nshape, nstrides, byte_off) = diagonal_layout(&shape, &strides, offset, ax1, ax2)?;
        data = data.offset(byte_off);
        // `numpy.diagonal` returns a read-only view over the original array.
        view_from(py, t, base, type_num, &nshape, &nstrides, data, false)
    }
}

pub unsafe fn diagonal(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let [a_o, off_o, ax1_o, ax2_o] =
            arguments([c"a", c"offset", c"axis1", c"axis2"], 4, args, named)?;
        if a_o.is_null() {
            return None;
        }
        if t.native
            && let Some(r) = diagonal_native(py, a_o, off_o, ax1_o, ax2_o)
        {
            return Some(r);
        }
        diagonal_impl(py, t, a_o, off_o, ax1_o, ax2_o, [0, 1])
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn trace_impl(
    py: Python<'_>,
    t: &Types,
    a_o: *mut PyObject,
    off_o: *mut PyObject,
    ax1_o: *mut PyObject,
    ax2_o: *mut PyObject,
    dtype_o: *mut PyObject,
    out_o: *mut PyObject,
    default_ax1: i64,
    default_ax2: i64,
) -> Output {
    unsafe {
        let a = array(t, a_o)?;
        let ndim = a.ndim;
        let offset = if off_o.is_null() {
            0
        } else {
            integer(off_o)? as isize
        };
        let ax1 = position(
            if ax1_o.is_null() {
                default_ax1
            } else {
                integer(ax1_o)?
            },
            ndim,
        )?;
        let ax2 = position(
            if ax2_o.is_null() {
                default_ax2
            } else {
                integer(ax2_o)?
            },
            ndim,
        )?;
        let shape = a.shape();
        let (d_shape, d_byte_strides, byte_off) =
            diagonal_layout(shape, &a.strides[..ndim], offset, ax1, ax2)?;
        let acc_default = a.kind.sum();
        let (out_kind, out_type) = parse_dtype(py, dtype_o, (acc_default, acc_default.type_num()))?;
        let d_ptr = a.data().offset(byte_off);
        let d_elem_strides: Vec<isize> = d_byte_strides
            .iter()
            .map(|s| s / a.kind.size() as isize)
            .collect();
        let out_shape = &d_shape[..d_shape.len() - 1];

        let mut out_ptr = none_is_null(out_o);
        let return_scalar = out_shape.is_empty() && out_ptr.is_null();
        let mut scalar_buf = [0u8; 8];
        let (dst, dst_es, dst_kind, dst_type, owned_new) = if !out_ptr.is_null() {
            let out_op = array(t, out_ptr)?;
            if out_op.shape() != out_shape || !writable_non_overlapping(t, out_ptr, &out_op, &[&a])
            {
                return None;
            }
            ffi::Py_INCREF(out_ptr);
            let oes = out_op.elements(out_op.shape());
            (
                out_op.data().cast_mut(),
                oes,
                out_op.kind,
                out_op.type_num,
                out_ptr,
            )
        } else if return_scalar {
            (
                scalar_buf.as_mut_ptr(),
                [0; MAX_NDIM],
                out_kind,
                out_type,
                null_mut(),
            )
        } else {
            out_ptr = new_array(py, t, out_type, out_shape, 0);
            if out_ptr.is_null() {
                return Some(out_ptr);
            }
            let ces = c_elem_strides(out_shape);
            let mut arr_es = [0isize; MAX_NDIM];
            arr_es[..out_shape.len()].copy_from_slice(&ces);
            (target::<u8>(out_ptr).0, arr_es, out_kind, out_type, out_ptr)
        };

        // Accumulate along the diagonal axis (`d_shape.last()`) into `acc_kind` (`I64`, `U64`, or `F64`/`F32`).
        let diag_len = *d_shape.last().unwrap_or(&0);
        let diag_step = *d_elem_strides.last().unwrap_or(&0);
        let outer_elems: usize = out_shape.iter().product();
        let acc_kind = if dst_kind.is_float() {
            dst_kind
        } else if matches!(
            a.kind,
            Kind::Bool | Kind::U8 | Kind::U16 | Kind::U32 | Kind::U64
        ) && !matches!(dst_kind, Kind::I8 | Kind::I16 | Kind::I32 | Kind::I64)
        {
            Kind::U64
        } else {
            Kind::I64
        };
        let mut sums = vec![Val::U(0); outer_elems];
        let mut out_idx = 0usize;
        if out_shape.is_empty() {
            sums[0] = sum_diag_line(d_ptr, diag_step, diag_len, a.kind, acc_kind);
        } else {
            let last_outer = out_shape[out_shape.len() - 1];
            let step_outer = d_elem_strides[out_shape.len() - 1];
            raw::lines(
                out_shape,
                [&d_elem_strides[..out_shape.len()]],
                |_, [at]| {
                    for j in 0..last_outer {
                        let p =
                            d_ptr.offset((at + j as isize * step_outer) * a.kind.size() as isize);
                        sums[out_idx] = sum_diag_line(p, diag_step, diag_len, a.kind, acc_kind);
                        out_idx += 1;
                    }
                },
            );
        }
        let ces = c_elem_strides(out_shape);
        // Write `sums` cleanly into `dst`.
        let mut ok = true;
        if out_shape.is_empty() {
            ok = write_line_vals(&sums[..1], dst, 0, dst_kind, None);
        } else {
            let mut k = 0usize;
            let last_o = out_shape[out_shape.len() - 1];
            let mut acc_es = [0isize; MAX_NDIM];
            acc_es[..out_shape.len()].copy_from_slice(&ces);
            raw::lines(out_shape, [&dst_es[..out_shape.len()]], |_, [dat]| {
                let mut dp = dst.offset(dat * dst_kind.size() as isize);
                let mut rem = last_o;
                while rem > 0 {
                    let chunk = rem.min(256);
                    if !write_line_vals(
                        &sums[k..k + chunk],
                        dp,
                        dst_es[out_shape.len() - 1],
                        dst_kind,
                        None,
                    ) {
                        ok = false;
                        return;
                    }
                    dp = dp.offset(
                        chunk as isize * dst_es[out_shape.len() - 1] * dst_kind.size() as isize,
                    );
                    k += chunk;
                    rem -= chunk;
                }
            });
        }
        if !ok {
            if !owned_new.is_null() {
                ffi::Py_DECREF(owned_new);
            }
            return None;
        }
        if return_scalar {
            Some(new_scalar(py, dst_type, scalar_buf.as_mut_ptr()))
        } else {
            Some(owned_new)
        }
    }
}

pub unsafe fn trace(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let [a_o, off_o, ax1_o, ax2_o, dtype_o, out_o] = arguments(
            [c"a", c"offset", c"axis1", c"axis2", c"dtype", c"out"],
            6,
            args,
            named,
        )?;
        if a_o.is_null() {
            return None;
        }
        if t.native
            && let Some(r) = trace_native(py, a_o, off_o, ax1_o, ax2_o, dtype_o, out_o)
        {
            return Some(r);
        }
        trace_impl(py, t, a_o, off_o, ax1_o, ax2_o, dtype_o, out_o, 0, 1)
    }
}

fn sum_diag_line(ptr: *const u8, step: isize, len: usize, src_kind: Kind, acc_kind: Kind) -> Val {
    let mut chunk_buf = [Val::U(0); 256];
    let mut si = 0i64;
    let mut su = 0u64;
    let mut sf32 = 0.0f32;
    let mut sf64 = 0.0f64;
    let sz = src_kind.size() as isize;
    let mut p = ptr;
    let mut rem = len;
    while rem > 0 {
        let chunk = rem.min(256);
        unsafe { read_line_vals(p, step, chunk, src_kind, &mut chunk_buf[..chunk]) };
        match acc_kind {
            Kind::F32 => {
                for &v in &chunk_buf[..chunk] {
                    sf32 += match v {
                        Val::I(x) => x as f32,
                        Val::U(x) => x as f32,
                        Val::F32(x) => x,
                        Val::F64(x) => x as f32,
                    };
                }
            }
            Kind::F64 => {
                for &v in &chunk_buf[..chunk] {
                    sf64 += match v {
                        Val::I(x) => x as f64,
                        Val::U(x) => x as f64,
                        Val::F32(x) => x as f64,
                        Val::F64(x) => x,
                    };
                }
            }
            Kind::U64 => {
                for &v in &chunk_buf[..chunk] {
                    let u = match v {
                        Val::I(x) => x as u64,
                        Val::U(x) => x,
                        Val::F32(x) => x as u64,
                        Val::F64(x) => x as u64,
                    };
                    su = su.wrapping_add(u);
                }
            }
            _ => {
                for &v in &chunk_buf[..chunk] {
                    let iv = match v {
                        Val::I(x) => x,
                        Val::U(x) => x as i64,
                        Val::F32(x) => x as i64,
                        Val::F64(x) => x as i64,
                    };
                    si = si.wrapping_add(iv);
                }
            }
        }
        p = unsafe { p.offset(chunk as isize * step * sz) };
        rem -= chunk;
    }
    match acc_kind {
        Kind::F32 => Val::F32(sf32),
        Kind::F64 => Val::F64(sf64),
        Kind::U64 => Val::U(su),
        _ => Val::I(si),
    }
}

// =========================================================================
// 3. Indexing & Selection (17 functions/methods)
// =========================================================================

pub unsafe fn argwhere(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let [a_o] = arguments([c"a"], 1, args, named)?;
        if a_o.is_null() {
            return None;
        }
        if t.native
            && let Some(r) = argwhere_native(py, a_o)
        {
            return Some(r);
        }
        let a = Operand::new(py, t, a_o)?;
        if a.ndim == 0 {
            let n = usize::from(with_type!(a.kind, T => (*a.data().cast::<T>()).truthy()));
            let new = new_array(py, t, Kind::POSITION.type_num(), &[n, 0], 0);
            return Some(new);
        }
        let cols = columns(py, t, &a);
        if cols.iter().any(|c| c.is_null()) {
            for c in cols {
                ffi::Py_XDECREF(c);
            }
            return Some(null_mut());
        }
        let ndim = a.ndim;
        let nrows = if cols.is_empty() {
            0
        } else {
            crate::array::of(cols[0]).dimensions.read() as usize
        };
        let new = new_array(py, t, Kind::POSITION.type_num(), &[nrows, ndim], 0);
        if !new.is_null() && nrows > 0 {
            let (dst, _) = target::<usize>(new);
            let col_ptrs: Vec<*const usize> = cols
                .iter()
                .map(|&c| target::<usize>(c).0 as *const usize)
                .collect();
            for r in 0..nrows {
                for (c, &cp) in col_ptrs.iter().enumerate() {
                    *dst.add(r * ndim + c) = *cp.add(r);
                }
            }
        }
        for c in cols {
            ffi::Py_DECREF(c);
        }
        Some(new)
    }
}

pub unsafe fn extract(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let [cond_o, arr_o] = arguments([c"condition", c"arr"], 2, args, named)?;
        if cond_o.is_null() || arr_o.is_null() {
            return None;
        }
        if t.native
            && let Some(r) = extract_native(py, cond_o, arr_o)
        {
            return Some(r);
        }
        let mut arena = Arena::default();
        let mut cond = arena.get(py, t, cond_o)?;
        let mut arr = arena.get(py, t, arr_o)?;
        cond.flatten();
        arr.flatten();
        if cond.shape[0] != arr.shape[0] {
            return None;
        }
        if cond.kind != Kind::Bool {
            cond.convert(Kind::Bool);
        }
        index_compress(py, t, &arr, &cond)
    }
}

unsafe fn compress_core(
    py: Python<'_>,
    t: &Types,
    cond_o: *mut PyObject,
    a_o: *mut PyObject,
    axis_o: *mut PyObject,
    out_o: *mut PyObject,
) -> Output {
    unsafe {
        if t.native
            && let Some(r) = compress_native(py, cond_o, a_o, axis_o, out_o)
        {
            return Some(r);
        }
        let mut arena = Arena::default();
        let mut a = arena.get(py, t, a_o)?;
        let mut cond = arena.get(py, t, cond_o)?;
        if cond.ndim != 1 {
            return None;
        }
        if cond.kind != Kind::Bool {
            cond.convert(Kind::Bool);
        }
        let ax_none = none_is_null(axis_o).is_null();
        let ax = if ax_none {
            a.flatten();
            0
        } else {
            position(integer(axis_o)?, a.ndim)?
        };
        let len = cond.shape[0];
        if len > a.shape[ax] {
            return None; // NumPy raises IndexError when condition exceeds axis length
        }
        let cs = cond.elements(cond.shape());
        let mp = cond.data().cast::<RawBool>();
        let mut at = Vec::with_capacity(len);
        for i in 0..len {
            if bool::from(*mp.offset(i as isize * cs[0])) {
                at.push(i);
            }
        }
        let mut out_shape = a.shape().to_vec();
        out_shape[ax] = at.len();
        let mut out_ptr = none_is_null(out_o);
        let res = if !out_ptr.is_null() {
            let out_op = array(t, out_ptr)?;
            if out_op.kind != a.kind
                || out_op.shape() != out_shape
                || !writable_non_overlapping(t, out_ptr, &out_op, &[&a, &cond])
            {
                return None;
            }
            ffi::Py_INCREF(out_ptr);
            out_ptr
        } else {
            out_ptr = new_array(py, t, a.type_num, &out_shape, 0);
            if out_ptr.is_null() {
                return Some(out_ptr);
            }
            out_ptr
        };
        if !out_shape.contains(&0) {
            let (dst, so) = target::<u8>(res);
            let dst_is_c = memory_order(&out_shape, &[&so[..out_shape.len()]]) == Some(0);
            if !dst_is_c {
                // Strided custom `out`: copy into temp C buffer if non-contiguous `out`.
                ffi::Py_DECREF(res);
                return None;
            }
            let sa = a.elements(a.shape());
            if a.ndim == 1 {
                let sz = a.kind.size();
                for (di, &si) in at.iter().enumerate() {
                    dst.add(di * sz).copy_from_nonoverlapping(
                        a.data().offset(si as isize * sa[0] * sz as isize),
                        sz,
                    );
                }
            } else {
                with_type!(a.kind, T => raw::take::<T>(
                    a.shape(),
                    ax,
                    (a.data().cast(), &sa[..a.ndim]),
                    &at,
                    dst.cast(),
                ));
            }
        }
        Some(res)
    }
}

pub unsafe fn compress(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let [cond_o, a_o, axis_o, out_o] =
            arguments([c"condition", c"a", c"axis", c"out"], 4, args, named)?;
        if cond_o.is_null() || a_o.is_null() {
            return None;
        }
        compress_core(py, t, cond_o, a_o, axis_o, out_o)
    }
}

pub unsafe fn ndarray_compress(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe {
        let [a_o, cond_o, axis_o, out_o] =
            arguments([c"self", c"condition", c"axis", c"out"], 4, args, named)?;
        if cond_o.is_null() || a_o.is_null() {
            return None;
        }
        compress_core(py, t, cond_o, a_o, axis_o, out_o)
    }
}

unsafe fn parse_choice_ops(
    arena: &mut Arena,
    py: Python<'_>,
    t: &Types,
    choices_o: *mut PyObject,
) -> Option<Vec<Operand>> {
    unsafe {
        if let Some((is_tup, len)) = seq_len(choices_o) {
            if len == 0 {
                return None;
            }
            let mut out = Vec::with_capacity(len);
            for i in 0..len {
                out.push(arena.get(py, t, seq_item(choices_o, is_tup, i))?);
            }
            return Some(out);
        }
        let (base, data, type_num, _, _, shape, strides) = raw_info(t, choices_o)?;
        if shape.is_empty() || shape[0] == 0 {
            return None;
        }
        let sub_shape = &shape[1..];
        let sub_strides = &strides[1..];
        let mut out = Vec::with_capacity(shape[0]);
        for i in 0..shape[0] {
            let v = view_from(
                py,
                t,
                base,
                type_num,
                sub_shape,
                sub_strides,
                data.offset(i as isize * strides[0]),
                false,
            )?;
            let op = Operand::new(py, t, v);
            if op.is_some() {
                arena.0.push(v);
            } else {
                ffi::Py_DECREF(v);
            }
            out.push(op?);
        }
        Some(out)
    }
}

unsafe fn choose_core(
    py: Python<'_>,
    t: &Types,
    a_o: *mut PyObject,
    choices_o: *mut PyObject,
    out_o: *mut PyObject,
    mode_o: *mut PyObject,
) -> Output {
    unsafe {
        if t.native
            && let Some(r) = choose_native(py, a_o, choices_o, out_o, mode_o)
        {
            return Some(r);
        }
        let mut arena = Arena::default();
        let mut idx = arena.get(py, t, a_o)?;
        if idx.kind.is_float() || idx.kind == Kind::Bool || idx.kind == Kind::U64 {
            return None;
        }
        let mode = parse_index_mode(mode_o)?;
        let choices = parse_choice_ops(&mut arena, py, t, choices_o)?;
        let out_kind = promote_ops(&choices)?;
        let mut shapes: Vec<&[usize]> = Vec::with_capacity(choices.len() + 1);
        shapes.push(idx.shape());
        for c in &choices {
            shapes.push(c.shape());
        }
        let Ok(out_shape) = broadcast_shapes(&shapes) else {
            return None;
        };
        if out_shape.is_empty() {
            return None;
        }
        idx.convert(Kind::I64);
        let idx_es = idx.elements(idx.shape());
        let Ok(idx_st) = broadcast_strides(idx.shape(), &idx_es[..idx.ndim], &out_shape) else {
            return None;
        };
        let mut typed_choices = Vec::with_capacity(choices.len());
        let mut choice_sts = Vec::with_capacity(choices.len());
        for mut c in choices {
            if c.weight != Weight::Typed {
                c.settle(out_kind)?;
            }
            let ces = c.elements(c.shape());
            let Ok(cst) = broadcast_strides(c.shape(), &ces[..c.ndim], &out_shape) else {
                return None;
            };
            let buf_len = c.shape().iter().product::<usize>();
            let mut flat_shape = c.shape().to_vec();
            let elem_es = ces[..c.ndim].to_vec();
            let _ = (&mut flat_shape, &elem_es, buf_len);
            typed_choices.push(c);
            choice_sts.push(cst);
        }
        // Note: convert any untyped/mismatched choice operand to `out_kind` lazily during flat copy.
        for c in &mut typed_choices {
            if c.kind != out_kind {
                c.convert(out_kind);
            }
        }
        // Recompute element strides after potential `convert`.
        for (k, c) in typed_choices.iter().enumerate() {
            let ces = c.elements(c.shape());
            choice_sts[k] = broadcast_strides(c.shape(), &ces[..c.ndim], &out_shape).ok()?;
        }

        let out_ptr = none_is_null(out_o);
        let res = if !out_ptr.is_null() {
            let out_op = array(t, out_ptr)?;
            if out_op.kind != out_kind || out_op.shape() != out_shape {
                return None;
            }
            let mut refs = vec![&idx];
            refs.extend(typed_choices.iter());
            if !writable_non_overlapping(t, out_ptr, &out_op, &refs) {
                return None;
            }
            ffi::Py_INCREF(out_ptr);
            out_ptr
        } else {
            let n = new_array(py, t, out_kind.type_num(), &out_shape, 0);
            if n.is_null() {
                return Some(n);
            }
            n
        };
        let total: usize = out_shape.iter().product();
        if total == 0 {
            return Some(res);
        }
        let (dst, so) = target::<u8>(res);
        let dst_es: Vec<isize> = so[..out_shape.len()]
            .iter()
            .map(|s| s / out_kind.size() as isize)
            .collect();
        // Flatten broadcast selection by iterating coordinates over `out_shape`.
        let n_choices = typed_choices.len();
        let sz = out_kind.size();
        let ndim = out_shape.len();
        let mut coord = vec![0usize; ndim];
        for _ in 0..total {
            let mut ioff = 0isize;
            let mut doff = 0isize;
            for d in 0..ndim {
                ioff += coord[d] as isize * idx_st[d];
                doff += coord[d] as isize * dst_es[d];
            }
            let raw_idx = *idx.data().cast::<i64>().offset(ioff);
            let Ok(ci) = resolve_index(raw_idx, n_choices, mode) else {
                ffi::Py_DECREF(res);
                return None;
            };
            let mut coff = 0isize;
            let cst = &choice_sts[ci];
            for d in 0..ndim {
                coff += coord[d] as isize * cst[d];
            }
            dst.offset(doff * sz as isize)
                .copy_from_nonoverlapping(typed_choices[ci].data().offset(coff * sz as isize), sz);
            for d in (0..ndim).rev() {
                coord[d] += 1;
                if coord[d] < out_shape[d] {
                    break;
                }
                coord[d] = 0;
            }
        }
        Some(res)
    }
}

fn promote_ops(ops: &[Operand]) -> Option<Kind> {
    common(Op::Add, ops).map(|x| x.0)
}

pub unsafe fn choose(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let [a_o, choices_o, out_o, mode_o] =
            arguments([c"a", c"choices", c"out", c"mode"], 4, args, named)?;
        if a_o.is_null() || choices_o.is_null() {
            return None;
        }
        choose_core(py, t, a_o, choices_o, out_o, mode_o)
    }
}

pub unsafe fn ndarray_choose(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe {
        let [a_o, choices_o, out_o, mode_o] =
            arguments([c"self", c"choices", c"out", c"mode"], 4, args, named)?;
        if a_o.is_null() || choices_o.is_null() {
            return None;
        }
        choose_core(py, t, a_o, choices_o, out_o, mode_o)
    }
}

pub unsafe fn select(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let [conds_o, choices_o, def_o] =
            arguments([c"condlist", c"choicelist", c"default"], 3, args, named)?;
        if conds_o.is_null() || choices_o.is_null() {
            return None;
        }
        if t.native
            && let Some(r) = select_native(py, conds_o, choices_o, def_o)
        {
            return Some(r);
        }
        let (ct, clen) = seq_len(conds_o)?;
        let (vt, vlen) = seq_len(choices_o)?;
        if clen == 0 || clen != vlen {
            return None;
        }
        let mut arena = Arena::default();
        let mut conds = Vec::with_capacity(clen);
        let mut choices = Vec::with_capacity(vlen);
        for i in 0..clen {
            let c = arena.get(py, t, seq_item(conds_o, ct, i))?;
            if c.kind != Kind::Bool {
                return None; // NumPy requires bool dtype in condlist
            }
            conds.push(c);
            choices.push(arena.get(py, t, seq_item(choices_o, vt, i))?);
        }
        let mut def = if def_o.is_null() {
            let zero = ffi::PyLong_FromLong(0);
            let op = Operand::new(py, t, zero);
            ffi::Py_DECREF(zero);
            op?
        } else {
            arena.get(py, t, def_o)?
        };
        let mut out_kind = promote_ops(&choices)?;
        if def.weight == Weight::Typed {
            out_kind = out_kind.promote(def.kind);
        } else {
            def.settle(out_kind)?;
            out_kind = out_kind.promote(def.kind);
        }
        let mut shapes: Vec<&[usize]> = Vec::with_capacity(clen * 2 + 1);
        for c in &conds {
            shapes.push(c.shape());
        }
        for v in &choices {
            shapes.push(v.shape());
        }
        shapes.push(def.shape());
        let Ok(out_shape) = broadcast_shapes(&shapes) else {
            return None;
        };
        if out_shape.is_empty() {
            return None;
        }
        def.convert(out_kind);
        for v in &mut choices {
            v.convert(out_kind);
        }
        let des = def.elements(def.shape());
        let Ok(dst_def_st) = broadcast_strides(def.shape(), &des[..def.ndim], &out_shape) else {
            return None;
        };
        let mut cond_sts = Vec::with_capacity(clen);
        let mut choice_sts = Vec::with_capacity(vlen);
        for c in &conds {
            let ces = c.elements(c.shape());
            cond_sts.push(broadcast_strides(c.shape(), &ces[..c.ndim], &out_shape).ok()?);
        }
        for v in &choices {
            let ves = v.elements(v.shape());
            choice_sts.push(broadcast_strides(v.shape(), &ves[..v.ndim], &out_shape).ok()?);
        }

        let new = new_array(py, t, out_kind.type_num(), &out_shape, 0);
        if new.is_null() || out_shape.contains(&0) {
            return Some(new);
        }
        let (dst, _) = target::<u8>(new);
        let sz = out_kind.size();
        let total: usize = out_shape.iter().product();
        let ndim = out_shape.len();
        let mut coord = vec![0usize; ndim];
        for linear in 0..total {
            let mut src_ptr = null();
            for k in 0..clen {
                let mut coff = 0isize;
                for d in 0..ndim {
                    coff += coord[d] as isize * cond_sts[k][d];
                }
                if bool::from(*conds[k].data().cast::<RawBool>().offset(coff)) {
                    let mut voff = 0isize;
                    for d in 0..ndim {
                        voff += coord[d] as isize * choice_sts[k][d];
                    }
                    src_ptr = choices[k].data().offset(voff * sz as isize);
                    break;
                }
            }
            if src_ptr.is_null() {
                let mut doff = 0isize;
                for d in 0..ndim {
                    doff += coord[d] as isize * dst_def_st[d];
                }
                src_ptr = def.data().offset(doff * sz as isize);
            }
            dst.add(linear * sz).copy_from_nonoverlapping(src_ptr, sz);
            for d in (0..ndim).rev() {
                coord[d] += 1;
                if coord[d] < out_shape[d] {
                    break;
                }
                coord[d] = 0;
            }
        }
        Some(new)
    }
}

pub unsafe fn piecewise(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe {
        if !named.is_empty() || args.len() != 3 {
            return None; // extra `*args, **kw` forwarded to callables via NumPy
        }
        let x_o = args[0];
        let cond_o = args[1];
        let func_o = args[2];
        let mut arena = Arena::default();
        let x = arena.get(py, t, x_o)?;
        if x.ndim == 0 {
            return None;
        }
        let x_shape = x.shape();
        let total: usize = x_shape.iter().product();
        let (ft, flen) = seq_len(func_o)?;
        let mut cond_masks: Vec<Vec<bool>> = Vec::new();
        if let Some(f) = fields(t, cond_o) {
            let cm = Operand::from_array(f)?;
            if cm.kind != Kind::Bool || cm.shape() != x_shape {
                return None;
            }
            let st = cm.elements(x_shape);
            let mut flat = Vec::with_capacity(total);
            raw::lines(x_shape, [&st[..x.ndim]], |_, [at]| {
                for i in 0..x_shape[x.ndim - 1] {
                    flat.push(bool::from(
                        *cm.data()
                            .cast::<RawBool>()
                            .offset(at + i as isize * st[x.ndim - 1]),
                    ));
                }
            });
            cond_masks.push(flat);
        } else if let Some((ct, clen)) = seq_len(cond_o) {
            if clen == 0 {
                return None;
            }
            // As NumPy does, a list whose first item is not a list or an array is one condition.
            let first = seq_item(cond_o, ct, 0);
            let items: Vec<_> = if ffi::PyList_Check(first) == 0
                && ffi::PyObject_TypeCheck(first, t.ndarray) == 0
                && ffi::Py_TYPE(first) != t.native_type
            {
                vec![cond_o]
            } else {
                (0..clen).map(|k| seq_item(cond_o, ct, k)).collect()
            };
            for item in items {
                let mut cm = arena.get(py, t, item)?;
                if cm.kind != Kind::Bool {
                    cm.convert(Kind::Bool);
                }
                let st = cm.elements(cm.shape());
                let Ok(bst) = broadcast_strides(cm.shape(), &st[..cm.ndim], x_shape) else {
                    return None;
                };
                let mut flat = Vec::with_capacity(total);
                let mut coord = vec![0usize; x.ndim];
                for _ in 0..total {
                    let mut off = 0isize;
                    for d in 0..x.ndim {
                        off += coord[d] as isize * bst[d];
                    }
                    flat.push(bool::from(*cm.data().cast::<RawBool>().offset(off)));
                    for d in (0..x.ndim).rev() {
                        coord[d] += 1;
                        if coord[d] < x_shape[d] {
                            break;
                        }
                        coord[d] = 0;
                    }
                }
                cond_masks.push(flat);
            }
        } else {
            return None;
        }
        let has_default = flen == cond_masks.len() + 1;
        if flen != cond_masks.len() && !has_default {
            return None;
        }
        let new = new_array(py, t, x.type_num, x_shape, 0);
        if new.is_null() {
            return Some(new);
        }
        let (dst, _) = target::<u8>(new);
        let sz = x.kind.size();
        std::ptr::write_bytes(dst, 0, total * sz);

        // Compute `otherwise` mask = `!any(cond_masks)`.
        if has_default {
            let mut otherwise = vec![true; total];
            for mask in &cond_masks {
                for (i, &b) in mask.iter().enumerate() {
                    if b {
                        otherwise[i] = false;
                    }
                }
            }
            cond_masks.push(otherwise);
        }

        let x_es = x.elements(x_shape);
        let mut flat_x: Option<Vec<u8>> = None;
        for (k, mask) in cond_masks.iter().enumerate() {
            let fobj = seq_item(func_o, ft, k);
            let active: Vec<usize> = mask
                .iter()
                .enumerate()
                .filter_map(|(i, &b)| b.then_some(i))
                .collect();
            if active.is_empty() {
                continue;
            }
            if ffi::PyCallable_Check(fobj) != 0 {
                let x_bytes = flat_x.get_or_insert_with(|| {
                    let mut buf = vec![0u8; total * sz];
                    copy_strided_c(x_shape, x.data(), &x_es[..x.ndim], buf.as_mut_ptr(), sz);
                    buf
                });
                let sub = new_array(py, t, x.type_num, &[active.len()], 0);
                if sub.is_null() {
                    ffi::Py_DECREF(new);
                    return Some(null_mut());
                }
                let (sptr, _) = target::<u8>(sub);
                for (di, &si) in active.iter().enumerate() {
                    sptr.add(di * sz)
                        .copy_from_nonoverlapping(x_bytes.as_ptr().add(si * sz), sz);
                }
                let call_args = ffi::PyTuple_Pack(1, sub);
                ffi::Py_DECREF(sub);
                if call_args.is_null() {
                    ffi::Py_DECREF(new);
                    return Some(null_mut());
                }
                let res_o = ffi::PyObject_CallObject(fobj, call_args);
                ffi::Py_DECREF(call_args);
                if res_o.is_null() {
                    ffi::Py_DECREF(new);
                    return Some(null_mut());
                }
                let Some(res_op) = Operand::new(py, t, res_o) else {
                    ffi::Py_DECREF(res_o);
                    ffi::Py_DECREF(new);
                    return None;
                };
                let mut res_buf = vec![0u8; active.len() * sz];
                let ok = if res_op.ndim == 0 {
                    let Some(sb) = scalar_bytes(py, t, res_o, x.kind) else {
                        ffi::Py_DECREF(res_o);
                        ffi::Py_DECREF(new);
                        return None;
                    };
                    fill_repeat(res_buf.as_mut_ptr(), sb.as_ptr(), active.len(), sz);
                    true
                } else if res_op.shape() == [active.len()] {
                    copy_operand_into_c(&res_op, res_buf.as_mut_ptr(), x.kind)
                } else {
                    false
                };
                ffi::Py_DECREF(res_o);
                if !ok {
                    ffi::Py_DECREF(new);
                    return None;
                }
                for (si, &di) in active.iter().enumerate() {
                    dst.add(di * sz)
                        .copy_from_nonoverlapping(res_buf.as_ptr().add(si * sz), sz);
                }
            } else {
                let Some(val) = scalar_bytes(py, t, fobj, x.kind) else {
                    ffi::Py_DECREF(new);
                    return None;
                };
                for &di in &active {
                    dst.add(di * sz).copy_from_nonoverlapping(val.as_ptr(), sz);
                }
            }
        }
        Some(new)
    }
}

pub unsafe fn place(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let [arr_o, mask_o, vals_o] = arguments([c"arr", c"mask", c"vals"], 3, args, named)?;
        if arr_o.is_null() || mask_o.is_null() || vals_o.is_null() {
            return None;
        }
        if t.native
            && let Some(r) = place_native(py, arr_o, mask_o, vals_o)
        {
            return Some(r);
        }
        let mut arena = Arena::default();
        let arr = array(t, arr_o)?;
        let mut mask = arena.get(py, t, mask_o)?;
        let mut vals = arena.get(py, t, vals_o)?;
        if mask.shape() != arr.shape() {
            return None;
        }
        if !writable_non_overlapping(t, arr_o, &arr, &[&mask, &vals]) {
            return None;
        }
        if mask.kind != Kind::Bool {
            mask.convert(Kind::Bool);
        }
        vals.flatten();
        let vlen = vals.shape[0];
        let mut vbuf = vec![0u8; vlen.max(1) * arr.kind.size()];
        if vlen > 0 && !copy_operand_into_c(&vals, vbuf.as_mut_ptr(), arr.kind) {
            return None;
        }
        let sz = arr.kind.size();
        let sa = arr.elements(arr.shape());
        let sm = mask.elements(mask.shape());
        let mut k = 0usize;
        let mut ok = true;
        if arr.ndim == 0 {
            if bool::from(*mask.data().cast::<RawBool>()) {
                if vlen == 0 {
                    return None;
                }
                arr.data()
                    .cast_mut()
                    .copy_from_nonoverlapping(vbuf.as_ptr(), sz);
            }
        } else {
            let last_n = arr.shape[arr.ndim - 1];
            raw::lines(arr.shape(), [&sa[..arr.ndim], &sm[..arr.ndim]], |_, at| {
                if !ok {
                    return;
                }
                let ap = arr.data().cast_mut().offset(at[0] * sz as isize);
                let mp = mask.data().cast::<RawBool>().offset(at[1]);
                for i in 0..last_n {
                    if bool::from(*mp.offset(i as isize * sm[arr.ndim - 1])) {
                        if vlen == 0 {
                            ok = false;
                            return;
                        }
                        ap.offset(i as isize * sa[arr.ndim - 1] * sz as isize)
                            .copy_from_nonoverlapping(vbuf.as_ptr().add((k % vlen) * sz), sz);
                        k += 1;
                    }
                }
            });
        }
        if !ok {
            return None;
        }
        ffi::Py_INCREF(ffi::Py_None());
        Some(ffi::Py_None())
    }
}

unsafe fn put_core(
    py: Python<'_>,
    t: &Types,
    a_o: *mut PyObject,
    ind_o: *mut PyObject,
    v_o: *mut PyObject,
    mode_o: *mut PyObject,
) -> Output {
    unsafe {
        if t.native
            && let Some(r) = put_native(py, a_o, ind_o, v_o, mode_o)
        {
            return Some(r);
        }
        let mut arena = Arena::default();
        let a = array(t, a_o)?;
        let mode = parse_index_mode(mode_o)?;
        let total: usize = a.shape().iter().product();
        let mut ind = arena.get(py, t, ind_o)?;
        if ind.kind.is_float() || ind.kind == Kind::Bool || ind.kind == Kind::U64 {
            return None;
        }
        ind.flatten();
        ind.convert(Kind::I64);
        let mut v = arena.get(py, t, v_o)?;
        v.flatten();
        if !writable_non_overlapping(t, a_o, &a, &[&ind, &v]) {
            return None;
        }
        let nind = ind.shape[0];
        let nv = v.shape[0];
        if nind > 0 && nv == 0 {
            return None;
        }
        let sz = a.kind.size();
        let mut vbuf = vec![0u8; nv.max(1) * sz];
        if nv > 0 && !copy_operand_into_c(&v, vbuf.as_mut_ptr(), a.kind) {
            return None;
        }
        let mut resolved = Vec::with_capacity(nind);
        let ip = ind.data().cast::<i64>();
        for k in 0..nind {
            let mut idx = *ip.add(k);
            if mode == IndexMode::Raise && idx < 0 {
                idx += total as i64;
            }
            let Ok(pos) = resolve_index(idx, total, mode) else {
                return None;
            };
            resolved.push(pos);
        }
        let shape = a.shape();
        let es = a.elements(shape);
        let is_c = a.ndim == 0 || memory_order(shape, &[&es[..a.ndim]]) == Some(0);
        if is_c {
            let dst = a.data().cast_mut();
            for (k, &pos) in resolved.iter().enumerate() {
                dst.add(pos * sz)
                    .copy_from_nonoverlapping(vbuf.as_ptr().add((k % nv) * sz), sz);
            }
        } else {
            let mut c_st = vec![1usize; a.ndim];
            for d in (0..a.ndim - 1).rev() {
                c_st[d] = c_st[d + 1] * shape[d + 1];
            }
            for (k, &pos) in resolved.iter().enumerate() {
                let mut rem = pos;
                let mut byte_off = 0isize;
                for d in 0..a.ndim {
                    let c = rem / c_st[d];
                    rem %= c_st[d];
                    byte_off += c as isize * a.strides[d];
                }
                a.data()
                    .cast_mut()
                    .offset(byte_off)
                    .copy_from_nonoverlapping(vbuf.as_ptr().add((k % nv) * sz), sz);
            }
        }
        ffi::Py_INCREF(ffi::Py_None());
        Some(ffi::Py_None())
    }
}

pub unsafe fn put(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let [a_o, ind_o, v_o, mode_o] = arguments([c"a", c"ind", c"v", c"mode"], 4, args, named)?;
        if a_o.is_null() || ind_o.is_null() || v_o.is_null() {
            return None;
        }
        put_core(py, t, a_o, ind_o, v_o, mode_o)
    }
}

pub unsafe fn ndarray_put(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe {
        let [a_o, ind_o, v_o, mode_o] =
            arguments([c"self", c"ind", c"v", c"mode"], 4, args, named)?;
        if a_o.is_null() || ind_o.is_null() || v_o.is_null() {
            return None;
        }
        put_core(py, t, a_o, ind_o, v_o, mode_o)
    }
}

pub unsafe fn putmask(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let [a_o, mask_o, vals_o] = arguments([c"a", c"mask", c"values"], 3, args, named)?;
        // `a` is positional-only: NumPy raises TypeError when it comes by name.
        if args.is_empty() || mask_o.is_null() || vals_o.is_null() {
            return None;
        }
        if t.native
            && let Some(r) = putmask_native(py, a_o, mask_o, vals_o)
        {
            return Some(r);
        }
        let mut arena = Arena::default();
        let a = array(t, a_o)?;
        let mut mask = arena.get(py, t, mask_o)?;
        let mut vals = arena.get(py, t, vals_o)?;
        if !writable_non_overlapping(t, a_o, &a, &[&mask, &vals]) {
            return None;
        }
        if mask.kind != Kind::Bool {
            mask.convert(Kind::Bool);
        }
        vals.flatten();
        let total: usize = a.shape().iter().product();
        let mtotal: usize = mask.shape().iter().product();
        if total != mtotal && mask.ndim != 0 {
            return None;
        }
        let vlen = vals.shape[0];
        if total > 0 && vlen == 0 {
            return None;
        }
        let sz = a.kind.size();
        let mut vbuf = vec![0u8; vlen.max(1) * sz];
        if vlen > 0 && !copy_operand_into_c(&vals, vbuf.as_mut_ptr(), a.kind) {
            return None;
        }
        let sa = a.elements(a.shape());
        let sm = mask.elements(mask.shape());
        let scalar_mask = mask.ndim == 0;
        let scalar_true = scalar_mask && bool::from(*mask.data().cast::<RawBool>());
        if scalar_mask && !scalar_true {
            ffi::Py_INCREF(ffi::Py_None());
            return Some(ffi::Py_None());
        }
        let mut flat_idx = 0usize;
        if a.ndim == 0 {
            a.data()
                .cast_mut()
                .copy_from_nonoverlapping(vbuf.as_ptr(), sz);
        } else if scalar_mask {
            let last_n = a.shape[a.ndim - 1];
            raw::lines(a.shape(), [&sa[..a.ndim]], |_, [at]| {
                let ap = a.data().cast_mut().offset(at * sz as isize);
                for i in 0..last_n {
                    ap.offset(i as isize * sa[a.ndim - 1] * sz as isize)
                        .copy_from_nonoverlapping(vbuf.as_ptr().add((flat_idx % vlen) * sz), sz);
                    flat_idx += 1;
                }
            });
        } else if mask.shape() == a.shape() {
            let last_n = a.shape[a.ndim - 1];
            raw::lines(a.shape(), [&sa[..a.ndim], &sm[..a.ndim]], |_, at| {
                let ap = a.data().cast_mut().offset(at[0] * sz as isize);
                let mp = mask.data().cast::<RawBool>().offset(at[1]);
                for i in 0..last_n {
                    if bool::from(*mp.offset(i as isize * sm[a.ndim - 1])) {
                        ap.offset(i as isize * sa[a.ndim - 1] * sz as isize)
                            .copy_from_nonoverlapping(
                                vbuf.as_ptr().add((flat_idx % vlen) * sz),
                                sz,
                            );
                    }
                    flat_idx += 1;
                }
            });
        } else {
            return None;
        }
        ffi::Py_INCREF(ffi::Py_None());
        Some(ffi::Py_None())
    }
}

pub unsafe fn take_along_axis(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe {
        let [arr_o, idx_o, axis_o] = arguments([c"arr", c"indices", c"axis"], 3, args, named)?;
        if arr_o.is_null() || idx_o.is_null() {
            return None;
        }
        if t.native
            && let Some(r) = take_along_axis_native(py, arr_o, idx_o, axis_o)
        {
            return Some(r);
        }
        let mut arena = Arena::default();
        let mut a = arena.get(py, t, arr_o)?;
        let mut idx = arena.get(py, t, idx_o)?;
        if idx.kind.is_float() || idx.kind == Kind::Bool || idx.kind == Kind::U64 {
            return None;
        }
        let ax = if !axis_o.is_null() && axis_o == ffi::Py_None() {
            if idx.ndim != 1 {
                return None;
            }
            a.flatten();
            0
        } else if axis_o.is_null() {
            a.ndim.checked_sub(1)?
        } else {
            position(integer(axis_o)?, a.ndim)?
        };
        if a.ndim != idx.ndim {
            return None;
        }
        let mut out_shape = Vec::with_capacity(a.ndim);
        for d in 0..a.ndim {
            if d == ax {
                out_shape.push(idx.shape[ax]);
            } else if a.shape[d] == idx.shape[d] {
                out_shape.push(a.shape[d]);
            } else if a.shape[d] == 1 {
                out_shape.push(idx.shape[d]);
            } else if idx.shape[d] == 1 {
                out_shape.push(a.shape[d]);
            } else {
                return None;
            }
        }
        idx.convert(Kind::I64);
        let new = new_array(py, t, a.type_num, &out_shape, 0);
        if new.is_null() || out_shape.contains(&0) {
            return Some(new);
        }
        let sa = a.elements(a.shape());
        let si = idx.elements(idx.shape());
        let mut a_bst = [0isize; MAX_NDIM];
        let mut i_bst = [0isize; MAX_NDIM];
        for d in 0..a.ndim {
            a_bst[d] = if d != ax && a.shape[d] == 1 && out_shape[d] != 1 {
                0
            } else {
                sa[d]
            };
            i_bst[d] = if d != ax && idx.shape[d] == 1 && out_shape[d] != 1 {
                0
            } else {
                si[d]
            };
        }
        let (dst, _) = target::<u8>(new);
        if !take_along_axis_raw(
            &out_shape,
            ax,
            a.shape[ax],
            (a.data(), &a_bst[..a.ndim]),
            (idx.data().cast(), &i_bst[..a.ndim]),
            dst,
            a.kind.size(),
        ) {
            ffi::Py_DECREF(new);
            return None;
        }
        Some(new)
    }
}

pub unsafe fn put_along_axis(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe {
        let [arr_o, idx_o, vals_o, axis_o] =
            arguments([c"arr", c"indices", c"values", c"axis"], 4, args, named)?;
        if arr_o.is_null() || idx_o.is_null() || vals_o.is_null() || axis_o.is_null() {
            return None;
        }
        if t.native
            && let Some(r) = put_along_axis_native(py, arr_o, idx_o, vals_o, axis_o)
        {
            return Some(r);
        }
        let mut arena = Arena::default();
        let mut a = array(t, arr_o)?;
        let mut idx = arena.get(py, t, idx_o)?;
        let mut vals = arena.get(py, t, vals_o)?;
        if idx.kind.is_float() || idx.kind == Kind::Bool || idx.kind == Kind::U64 {
            return None;
        }
        let ax = if axis_o == ffi::Py_None() {
            return None; // NumPy flattened view mutation is easiest via NumPy or 1D check
        } else {
            position(integer(axis_o)?, a.ndim)?
        };
        if a.ndim != idx.ndim {
            return None;
        }
        if !writable_non_overlapping(t, arr_o, &a, &[&idx, &vals]) {
            return None;
        }
        let mut iter_shape = Vec::with_capacity(a.ndim);
        for d in 0..a.ndim {
            if d == ax {
                iter_shape.push(idx.shape[ax]);
            } else if a.shape[d] == idx.shape[d] || idx.shape[d] == 1 {
                iter_shape.push(a.shape[d]);
            } else {
                return None;
            }
        }
        idx.convert(Kind::I64);
        if vals.weight != Weight::Typed {
            vals.settle(a.kind)?;
        }
        if vals.kind != a.kind {
            vals.convert(a.kind);
        }
        let ves = vals.elements(vals.shape());
        let Ok(v_bst) = broadcast_strides(vals.shape(), &ves[..vals.ndim], &iter_shape) else {
            return None;
        };
        let sa = a.elements(a.shape());
        let si = idx.elements(idx.shape());
        let mut i_bst = [0isize; MAX_NDIM];
        for d in 0..a.ndim {
            i_bst[d] = if d != ax && idx.shape[d] == 1 && iter_shape[d] != 1 {
                0
            } else {
                si[d]
            };
        }
        if !put_along_axis_raw(
            &iter_shape,
            ax,
            a.shape[ax],
            (a.data().cast_mut(), &sa[..a.ndim]),
            (idx.data().cast(), &i_bst[..a.ndim]),
            (vals.data(), &v_bst[..a.ndim]),
            a.kind.size(),
        ) {
            return None;
        }
        let _ = &mut a;
        ffi::Py_INCREF(ffi::Py_None());
        Some(ffi::Py_None())
    }
}

pub unsafe fn ravel_multi_index(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe {
        let [multi_o, dims_o, mode_o, order_o] =
            arguments([c"multi_index", c"dims", c"mode", c"order"], 4, args, named)?;
        if multi_o.is_null() || dims_o.is_null() {
            return None;
        }
        if t.native
            && let Some(r) = ravel_multi_index_native(py, multi_o, dims_o, mode_o, order_o)
        {
            return Some(r);
        }
        let (mt, mlen) = seq_len(multi_o)?;
        let (dt, dlen) = seq_len(dims_o)?;
        if mlen != dlen || dlen == 0 {
            return None;
        }
        let mut dims = Vec::with_capacity(dlen);
        for d in 0..dlen {
            dims.push(usize::try_from(integer(seq_item(dims_o, dt, d))?).ok()?);
        }
        let mode = parse_index_mode(mode_o)?;
        let f_order = parse_order_cf(order_o)?;
        let mut arena = Arena::default();
        let mut ops = Vec::with_capacity(mlen);
        for k in 0..mlen {
            let mut op = arena.get(py, t, seq_item(multi_o, mt, k))?;
            if op.kind.is_float() || op.kind == Kind::Bool || op.kind == Kind::U64 {
                return None;
            }
            op.convert(Kind::I64);
            ops.push(op);
        }
        let shapes: Vec<&[usize]> = ops.iter().map(Operand::shape).collect();
        let Ok(out_shape) = broadcast_shapes(&shapes) else {
            return None;
        };
        let is_scalar = out_shape.is_empty();
        let total: usize = out_shape.iter().product::<usize>().max(1);
        let mut coords: Vec<Vec<i64>> = Vec::with_capacity(mlen);
        for op in &ops {
            let es = op.elements(op.shape());
            let bst = broadcast_strides(op.shape(), &es[..op.ndim], &out_shape).ok()?;
            let mut flat = Vec::with_capacity(total);
            if is_scalar {
                flat.push(*op.data().cast::<i64>());
            } else {
                let mut c = vec![0usize; out_shape.len()];
                for _ in 0..total {
                    let mut off = 0isize;
                    for d in 0..out_shape.len() {
                        off += c[d] as isize * bst[d];
                    }
                    flat.push(*op.data().cast::<i64>().offset(off));
                    for d in (0..out_shape.len()).rev() {
                        c[d] += 1;
                        if c[d] < out_shape[d] {
                            break;
                        }
                        c[d] = 0;
                    }
                }
            }
            coords.push(flat);
        }
        let refs: Vec<&[i64]> = coords.iter().map(Vec::as_slice).collect();
        if is_scalar {
            let mut val = [0i64; 1];
            ravel_multi_index_raw(&refs, &dims, mode, f_order, &mut val).ok()?;
            return Some(new_scalar(
                py,
                Kind::I64.type_num(),
                val.as_mut_ptr().cast(),
            ));
        }
        let new = new_array(py, t, Kind::I64.type_num(), &out_shape, 0);
        if !new.is_null() && !out_shape.contains(&0) {
            let (dst, _) = target::<i64>(new);
            let slice = std::slice::from_raw_parts_mut(dst, total);
            if ravel_multi_index_raw(&refs, &dims, mode, f_order, slice).is_err() {
                ffi::Py_DECREF(new);
                return None;
            }
        }
        Some(new)
    }
}

pub unsafe fn unravel_index(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe {
        let [idx_o, sh_o, order_o] = arguments([c"indices", c"shape", c"order"], 3, args, named)?;
        if idx_o.is_null() || sh_o.is_null() {
            return None;
        }
        if t.native
            && let Some(r) = unravel_index_native(py, idx_o, sh_o, order_o)
        {
            return Some(r);
        }
        let f_order = parse_order_cf(order_o)?;
        let dims: Vec<usize> = if let Some(n) = integer(sh_o) {
            vec![usize::try_from(n).ok()?]
        } else {
            let (st, slen) = seq_len(sh_o)?;
            let mut v = Vec::with_capacity(slen);
            for i in 0..slen {
                v.push(usize::try_from(integer(seq_item(sh_o, st, i))?).ok()?);
            }
            v
        };
        if dims.is_empty() {
            return None;
        }
        let mut arena = Arena::default();
        let mut idx = arena.get(py, t, idx_o)?;
        if idx.kind.is_float() || idx.kind == Kind::Bool || idx.kind == Kind::U64 {
            return None;
        }
        let out_shape = idx.shape().to_vec();
        let is_scalar = out_shape.is_empty();
        idx.convert(Kind::I64);
        let es = idx.elements(idx.shape());
        let total: usize = out_shape.iter().product::<usize>().max(1);
        let mut flat = vec![0i64; total];
        if !out_shape.contains(&0) {
            copy_strided_c(
                &out_shape,
                idx.data(),
                &es[..idx.ndim],
                flat.as_mut_ptr().cast(),
                8,
            );
        }
        let mut cols = vec![Vec::new(); dims.len()];
        let use_slice = if out_shape.contains(&0) {
            &[][..]
        } else {
            &flat[..]
        };
        unravel_index_raw(use_slice, &dims, f_order, &mut cols).ok()?;
        let mut out_items = Vec::with_capacity(dims.len());
        if is_scalar {
            for col in &mut cols {
                let s = new_scalar(py, Kind::I64.type_num(), col.as_mut_ptr().cast());
                out_items.push(s);
            }
        } else {
            for col in &cols {
                out_items.push(row(py, t, Kind::I64.type_num(), &out_shape, col));
            }
        }
        Some(tuple(out_items))
    }
}

pub unsafe fn ix_(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        if !named.is_empty() || args.len() > MAX_NDIM {
            return None;
        }
        if t.native
            && let Some(r) = ix_native(py, args)
        {
            return Some(r);
        }
        let ndim = args.len();
        let mut arrays = Vec::with_capacity(ndim);
        for (ax, &arg) in args.iter().enumerate() {
            // Empty list/tuple -> int64 empty 1D array in `np.ix_`!
            if let Some((_, 0)) = seq_len(arg) {
                let mut sh = vec![1usize; ndim];
                sh[ax] = 0;
                arrays.push(new_array(py, t, Kind::I64.type_num(), &sh, 0));
                continue;
            }
            let mut arena = Arena::default();
            let op = arena.get(py, t, arg)?;
            if op.ndim != 1 {
                for p in arrays {
                    ffi::Py_DECREF(p);
                }
                return None;
            }
            let item = if op.kind == Kind::Bool {
                let mut cols = columns(py, t, &op);
                let col = cols.pop()?;
                let n = crate::array::of(col).dimensions.read() as usize;
                let mut sh = vec![1usize; ndim];
                sh[ax] = n;
                let reshaped = new_array(py, t, Kind::POSITION.type_num(), &sh, 0);
                if !reshaped.is_null() && n > 0 {
                    target::<usize>(reshaped)
                        .0
                        .copy_from_nonoverlapping(target::<usize>(col).0, n);
                }
                ffi::Py_DECREF(col);
                reshaped
            } else {
                let mut sh = vec![1usize; ndim];
                sh[ax] = op.shape[0];
                let res = new_array(py, t, op.type_num, &sh, 0);
                if !res.is_null() && op.shape[0] > 0 {
                    let es = op.elements(op.shape());
                    copy_strided_c(
                        &[op.shape[0]],
                        op.data(),
                        &[es[0]],
                        target::<u8>(res).0,
                        op.kind.size(),
                    );
                }
                res
            };
            arrays.push(item);
        }
        Some(tuple(arrays))
    }
}

// =========================================================================
// 4. Bit Packing (2 functions)
// =========================================================================

unsafe fn parse_bitorder(obj: *mut PyObject) -> Option<BitOrder> {
    unsafe {
        if none_is_null(obj).is_null() || ascii_eq(obj, c"big") {
            Some(BitOrder::Big)
        } else if ascii_eq(obj, c"little") {
            Some(BitOrder::Little)
        } else {
            None
        }
    }
}

pub unsafe fn packbits(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let [a_o, axis_o, order_o] = arguments([c"a", c"axis", c"bitorder"], 3, args, named)?;
        if a_o.is_null() {
            return None;
        }
        if t.native
            && let Some(r) = packbits_native(py, a_o, axis_o, order_o)
        {
            return Some(r);
        }
        let mut arena = Arena::default();
        let mut a = arena.get(py, t, a_o)?;
        if a.kind.is_float() {
            return None;
        }
        let bitorder = parse_bitorder(order_o)?;
        let ax = if none_is_null(axis_o).is_null() {
            a.flatten();
            0
        } else {
            position(integer(axis_o)?, a.ndim)?
        };
        let mut out_shape = a.shape().to_vec();
        out_shape[ax] = out_shape[ax].div_ceil(8);
        let new = new_array(py, t, NPY_TYPES::NPY_UBYTE as c_int, &out_shape, 0);
        if !new.is_null() && !out_shape.contains(&0) {
            let (dst, so) = target::<u8>(new);
            let sa = a.elements(a.shape());
            with_type!(a.kind, T => packbits_raw::<T>(
                a.shape(),
                ax,
                (a.data().cast(), &sa[..a.ndim]),
                (dst, &so[..out_shape.len()]),
                bitorder,
            ));
        }
        Some(new)
    }
}

pub unsafe fn unpackbits(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe {
        let [a_o, axis_o, count_o, order_o] =
            arguments([c"a", c"axis", c"count", c"bitorder"], 4, args, named)?;
        if a_o.is_null() {
            return None;
        }
        if t.native
            && let Some(r) = unpackbits_native(py, a_o, axis_o, count_o, order_o)
        {
            return Some(r);
        }
        let mut arena = Arena::default();
        let mut a = arena.get(py, t, a_o)?;
        if a.kind != Kind::U8 {
            return None;
        }
        let bitorder = parse_bitorder(order_o)?;
        let ax = if none_is_null(axis_o).is_null() {
            a.flatten();
            0
        } else {
            position(integer(axis_o)?, a.ndim)?
        };
        let max_bits = a.shape[ax].checked_mul(8)?;
        let count_arg = none_is_null(count_o);
        let out_axis_len = if count_arg.is_null() {
            max_bits
        } else {
            let c = integer(count_arg)? as isize;
            if c >= 0 {
                c as usize
            } else {
                max_bits.saturating_sub((-c) as usize)
            }
        };
        let mut out_shape = a.shape().to_vec();
        out_shape[ax] = out_axis_len;
        let new = new_array(py, t, NPY_TYPES::NPY_UBYTE as c_int, &out_shape, 0);
        if !new.is_null() && !out_shape.contains(&0) {
            let (dst, so) = target::<u8>(new);
            let sa = a.elements(a.shape());
            unpackbits_raw(
                a.shape(),
                ax,
                (a.data(), &sa[..a.ndim]),
                out_axis_len,
                (dst, &so[..out_shape.len()]),
                bitorder,
            );
        }
        Some(new)
    }
}

// =========================================================================
// 5. Dtype / Layout Conversion & Array Creation (9 functions/methods)
// =========================================================================

unsafe fn return_existing_or_view(py: Python<'_>, t: &Types, obj: *mut PyObject) -> *mut PyObject {
    unsafe {
        if ffi::Py_TYPE(obj) == t.array || ffi::Py_TYPE(obj) == t.native_type {
            ffi::Py_INCREF(obj);
            obj
        } else {
            PY_ARRAY_API.PyArray_View(py, obj.cast(), null_mut(), t.array)
        }
    }
}

unsafe fn astype_core(
    py: Python<'_>,
    t: &Types,
    x_o: *mut PyObject,
    dtype_o: *mut PyObject,
    order: OrderOpt,
    casting: Casting,
    copy_flag: bool,
) -> Output {
    unsafe {
        if t.native
            && let Some(r) = astype_native(py, t, x_o, dtype_o, order, casting, copy_flag)
        {
            return Some(r);
        }
        let f = fields(t, x_o)?;
        let a = Operand::from_array(f)?;
        if a.ndim == 0 {
            return None;
        }
        let (dst_kind, dst_type) = parse_dtype(py, dtype_o, (a.kind, a.type_num))?;
        if !can_cast(a.kind, dst_kind, casting) {
            return None;
        }
        let shape = a.shape();
        let es = a.elements(shape);
        let cur = memory_order(shape, &[&es[..a.ndim]]);
        let order_ok = in_order(order, f.flags);
        if !copy_flag && a.kind == dst_kind && a.type_num == dst_type && order_ok {
            return Some(return_existing_or_view(py, t, x_o));
        }
        if order == OrderOpt::K && cur.is_none() {
            return None;
        }
        let f_out = fortran_out(order, f.flags, cur);
        let npy_flags = if f_out { NPY_ARRAY_F_CONTIGUOUS } else { 0 };
        let new = new_array(py, t, dst_type, shape, npy_flags);
        if !new.is_null() && !shape.contains(&0) {
            let (dst, so) = target::<u8>(new);
            let d_es: Vec<isize> = so[..a.ndim]
                .iter()
                .map(|s| s / dst_kind.size() as isize)
                .collect();
            if !cast_strided(
                shape,
                (a.data(), &es[..a.ndim], a.kind),
                (dst, &d_es, dst_kind),
                None,
            ) {
                ffi::Py_DECREF(new);
                return None;
            }
        }
        Some(new)
    }
}

pub unsafe fn astype(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let [x_o, dtype_o, copy_o, dev_o] =
            arguments([c"x", c"dtype", c"copy", c"device"], 4, args, named)?;
        if x_o.is_null() || dtype_o.is_null() || !none_is_null(dev_o).is_null() {
            return None;
        }
        let copy_flag = if copy_o.is_null() {
            true
        } else {
            flag(copy_o)?
        };
        astype_core(py, t, x_o, dtype_o, OrderOpt::K, Casting::Unsafe, copy_flag)
    }
}

pub unsafe fn ndarray_astype(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe {
        let [x_o, dtype_o, order_o, cast_o, subok_o, copy_o] = arguments(
            [c"self", c"dtype", c"order", c"casting", c"subok", c"copy"],
            6,
            args,
            named,
        )?;
        if x_o.is_null() || dtype_o.is_null() {
            return None;
        }
        let order = parse_order_full(order_o, OrderOpt::K)?;
        let casting = parse_casting(cast_o, Casting::Unsafe)?;
        if !subok_o.is_null() {
            let _ = flag(subok_o)?;
        }
        let copy_flag = if copy_o.is_null() {
            true
        } else {
            flag(copy_o)?
        };
        astype_core(py, t, x_o, dtype_o, order, casting, copy_flag)
    }
}

unsafe fn alloc_converted(
    py: Python<'_>,
    t: &Types,
    op: &Operand,
    dst_kind: Kind,
    dst_type: c_int,
    f_out: bool,
    target_ndim: usize,
) -> Output {
    unsafe {
        let mut out_shape = vec![1; target_ndim - op.ndim];
        out_shape.extend_from_slice(op.shape());
        let es = op.elements(op.shape());
        let pad_axes = target_ndim - op.ndim;
        let mut src_es = vec![0isize; target_ndim];
        src_es[pad_axes..].copy_from_slice(&es[..op.ndim]);
        let new = new_array(
            py,
            t,
            dst_type,
            &out_shape,
            if f_out { NPY_ARRAY_F_CONTIGUOUS } else { 0 },
        );
        if !new.is_null() && !out_shape.contains(&0) {
            let (dst, so) = target::<u8>(new);
            let d_es: Vec<isize> = so[..target_ndim]
                .iter()
                .map(|s| s / dst_kind.size() as isize)
                .collect();
            if !cast_strided(
                &out_shape,
                (op.data(), &src_es, op.kind),
                (dst, &d_es, dst_kind),
                None,
            ) {
                ffi::Py_DECREF(new);
                return None;
            }
        }
        Some(new)
    }
}

unsafe fn to_array_core(
    py: Python<'_>,
    t: &Types,
    a_o: *mut PyObject,
    dtype_o: *mut PyObject,
    order: OrderOpt,
    copy_opt: Option<bool>,
    ndmin: usize,
) -> Output {
    unsafe {
        if t.native
            && let Some(r) = to_array_native(py, t, a_o, dtype_o, order, copy_opt, ndmin)
        {
            return Some(r);
        }
        if let Some(f) = fields(t, a_o) {
            let op = Operand::from_array(f)?;
            let target_ndim = op.ndim.max(ndmin);
            if target_ndim == 0 || target_ndim > MAX_NDIM {
                return None;
            }
            let (dst_kind, dst_type) = parse_dtype(py, dtype_o, (op.kind, op.type_num))?;
            let shape = op.shape();
            let es = op.elements(shape);
            let cur = memory_order(shape, &[&es[..op.ndim]]);
            let order_ok = in_order(order, f.flags);
            if copy_opt != Some(true) && op.kind == dst_kind && order_ok && op.ndim >= ndmin {
                if op.type_num == dst_type {
                    return Some(return_existing_or_view(py, t, a_o));
                }
                // An equivalent dtype, such as long and longlong: a view with the one asked for.
                let descr = PY_ARRAY_API.PyArray_DescrFromType(py, dst_type);
                let view = crate::native::numpy_of(py, a_o);
                if view.is_null() {
                    return Some(view);
                }
                return Some(PY_ARRAY_API.PyArray_View(py, view.cast(), descr, t.array));
            }
            if copy_opt == Some(false) {
                return None;
            }
            if order == OrderOpt::K && cur.is_none() && op.ndim == target_ndim {
                return None;
            }
            let f_out = fortran_out(order, f.flags, cur);
            return alloc_converted(py, t, &op, dst_kind, dst_type, f_out, target_ndim);
        }
        let sequence = ffi::PyList_CheckExact(a_o) != 0 || ffi::PyTuple_CheckExact(a_o) != 0;
        if !sequence && (ndmin == 0 || Operand::new(py, t, a_o).is_none()) {
            return None;
        }
        let descr = match none_is_null(dtype_o).is_null() {
            true => null_mut(),
            false => {
                let (_, type_num) = parse_dtype(py, dtype_o, (Kind::F64, 0))?;
                PY_ARRAY_API.PyArray_DescrFromType(py, type_num)
            }
        };
        // NumPy coerces into the dtype, so values it cannot hold raise as there. Its errors stand:
        // trying again would run the `__len__` and `__getitem__` of the items a second time.
        let arr = PY_ARRAY_API.PyArray_FromAny(py, a_o, descr, 0, 0, 0, null_mut());
        if arr.is_null() {
            return Some(arr);
        }
        let out = match fields(t, arr).and_then(|f| Operand::from_array(f)) {
            Some(op) if op.ndim.max(ndmin) > 0 && op.ndim.max(ndmin) <= MAX_NDIM => {
                let target_ndim = op.ndim.max(ndmin);
                alloc_converted(
                    py,
                    t,
                    &op,
                    op.kind,
                    op.type_num,
                    order == OrderOpt::F,
                    target_ndim,
                )
            }
            _ => None,
        };
        ffi::Py_DECREF(arr);
        out
    }
}

pub unsafe fn ascontiguousarray(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe {
        let [a_o, dtype_o, like_o] = arguments([c"a", c"dtype", c"like"], 3, args, named)?;
        if a_o.is_null() || !none_is_null(like_o).is_null() {
            return None;
        }
        to_array_core(py, t, a_o, dtype_o, OrderOpt::C, None, 1)
    }
}

pub unsafe fn asfortranarray(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe {
        let [a_o, dtype_o, like_o] = arguments([c"a", c"dtype", c"like"], 3, args, named)?;
        if a_o.is_null() || !none_is_null(like_o).is_null() {
            return None;
        }
        to_array_core(py, t, a_o, dtype_o, OrderOpt::F, None, 1)
    }
}

pub unsafe fn asarray_chkfinite(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe {
        let [a_o, dtype_o, order_o] = arguments([c"a", c"dtype", c"order"], 3, args, named)?;
        if a_o.is_null() {
            return None;
        }
        let order = parse_order_full(order_o, OrderOpt::C)?;
        if t.native
            && let Some((a, _)) = dyn_of(py, a_o)
            && !manip_dyn::all_finite(&a)
        {
            return None; // NumPy raises ValueError: array must not contain infs or NaNs
        }
        let res = to_array_core(py, t, a_o, dtype_o, order, None, 0)?;
        let Some(f) = fields(t, res) else {
            ffi::Py_DECREF(res);
            return None;
        };
        let Some(op) = Operand::from_array(f) else {
            ffi::Py_DECREF(res);
            return None;
        };
        if op.kind.is_float() && !op.shape().contains(&0) {
            let es = op.elements(op.shape());
            let mut finite = true;
            if op.kind == Kind::F64 {
                let last_n = op.shape[op.ndim - 1];
                raw::lines(op.shape(), [&es[..op.ndim]], |_, [at]| {
                    let p = op.data().cast::<f64>().offset(at);
                    for i in 0..last_n {
                        finite &= (*p.offset(i as isize * es[op.ndim - 1])).is_finite();
                    }
                });
            } else {
                let last_n = op.shape[op.ndim - 1];
                raw::lines(op.shape(), [&es[..op.ndim]], |_, [at]| {
                    let p = op.data().cast::<f32>().offset(at);
                    for i in 0..last_n {
                        finite &= (*p.offset(i as isize * es[op.ndim - 1])).is_finite();
                    }
                });
            }
            if !finite {
                ffi::Py_DECREF(res);
                return None; // NumPy raises ValueError: array must not contain infs or NaNs
            }
        }
        Some(res)
    }
}

pub unsafe fn require(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let [a_o, dtype_o, req_o, like_o] =
            arguments([c"a", c"dtype", c"requirements", c"like"], 4, args, named)?;
        if a_o.is_null() || !none_is_null(like_o).is_null() {
            return None;
        }
        let mut req_c = false;
        let mut req_f = false;
        let mut req_a = true;
        let mut req_own = false;
        let mut req_w = false;
        let add_flag = |s: *mut PyObject| -> Option<(bool, bool, bool, bool, bool)> {
            let (mut c, mut f, mut a, mut o, mut w) = (false, false, false, false, false);
            if ascii_eq(s, c"C") || ascii_eq(s, c"C_CONTIGUOUS") || ascii_eq(s, c"CONTIGUOUS") {
                c = true;
            } else if ascii_eq(s, c"F") || ascii_eq(s, c"F_CONTIGUOUS") || ascii_eq(s, c"FORTRAN") {
                f = true;
            } else if ascii_eq(s, c"A") || ascii_eq(s, c"ALIGNED") {
                a = true;
            } else if ascii_eq(s, c"O") || ascii_eq(s, c"OWNDATA") {
                o = true;
            } else if ascii_eq(s, c"W") || ascii_eq(s, c"WRITEABLE") {
                w = true;
            } else if ascii_eq(s, c"E") || ascii_eq(s, c"ENSUREARRAY") {
                // `ensurearray` keeps `ndarray` / `Array`
            } else {
                return None;
            }
            Some((c, f, a, o, w))
        };
        if !none_is_null(req_o).is_null() {
            if ffi::PyUnicode_CheckExact(req_o) != 0 {
                let (c, f, a, o, w) = add_flag(req_o)?;
                req_c |= c;
                req_f |= f;
                req_a |= a;
                req_own |= o;
                req_w |= w;
            } else if let Some((st, slen)) = seq_len(req_o) {
                for i in 0..slen {
                    let (c, f, a, o, w) = add_flag(seq_item(req_o, st, i))?;
                    req_c |= c;
                    req_f |= f;
                    req_a |= a;
                    req_own |= o;
                    req_w |= w;
                }
            } else {
                return None;
            }
        }
        let _ = req_a;
        if req_c && req_f {
            return None;
        }
        let f_fields = fields(t, a_o)?;
        let need_copy = (req_own && (f_fields.flags & NPY_ARRAY_OWNDATA == 0))
            || (req_w && (f_fields.flags & NPY_ARRAY_WRITEABLE == 0));
        let order = if req_f {
            OrderOpt::F
        } else if req_c {
            OrderOpt::C
        } else {
            OrderOpt::A
        };
        to_array_core(
            py,
            t,
            a_o,
            dtype_o,
            order,
            if need_copy { Some(true) } else { None },
            0,
        )
    }
}

pub unsafe fn array_fn(py: Python<'_>, t: &Types, args: &[*mut PyObject], named: &Named) -> Output {
    unsafe {
        let [obj_o, dtype_o, copy_o, order_o, subok_o, ndmin_o, like_o] = arguments(
            [
                c"object", c"dtype", c"copy", c"order", c"subok", c"ndmin", c"like",
            ],
            7,
            args,
            named,
        )?;
        if obj_o.is_null() || !none_is_null(like_o).is_null() {
            return None;
        }
        let copy_opt = if copy_o.is_null() {
            Some(true)
        } else if copy_o == ffi::Py_None() {
            None
        } else {
            Some(flag(copy_o)?)
        };
        let order = parse_order_full(order_o, OrderOpt::K)?;
        if !subok_o.is_null() {
            let _ = flag(subok_o)?;
        }
        let ndmin = if ndmin_o.is_null() {
            0
        } else {
            usize::try_from(integer(ndmin_o)?).ok()?
        };
        to_array_core(py, t, obj_o, dtype_o, order, copy_opt, ndmin)
    }
}

pub unsafe fn asarray_fn(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe {
        let [a_o, dtype_o, order_o, dev_o, copy_o, like_o] = arguments(
            [c"a", c"dtype", c"order", c"device", c"copy", c"like"],
            6,
            args,
            named,
        )?;
        if a_o.is_null() || !none_is_null(dev_o).is_null() || !none_is_null(like_o).is_null() {
            return None;
        }
        let order = parse_order_full(order_o, OrderOpt::K)?;
        let copy_opt = if none_is_null(copy_o).is_null() {
            None
        } else {
            Some(flag(copy_o)?)
        };
        to_array_core(py, t, a_o, dtype_o, order, copy_opt, 0)
    }
}

pub unsafe fn asanyarray(
    py: Python<'_>,
    t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe {
        let [a_o, dtype_o, order_o, dev_o, copy_o, like_o] = arguments(
            [c"a", c"dtype", c"order", c"device", c"copy", c"like"],
            6,
            args,
            named,
        )?;
        if a_o.is_null() || !none_is_null(dev_o).is_null() || !none_is_null(like_o).is_null() {
            return None;
        }
        let order = parse_order_full(order_o, OrderOpt::K)?;
        let copy_opt = if none_is_null(copy_o).is_null() {
            None
        } else {
            Some(flag(copy_o)?)
        };
        to_array_core(py, t, a_o, dtype_o, order, copy_opt, 0)
    }
}

// =========================================================================
// 6. Native mode: numers' own arrays through `numers::manip_dyn`
// =========================================================================
//
// Each function returns `None` for what the core does not take (lists, opaque types, cases NumPy
// raises for); the old path, and then NumPy, carry on with those.

/// A core array for `obj`, a numers array or a NumPy array of a type numers keeps, with NumPy's type
/// number of its elements.
unsafe fn dyn_of(py: Python<'_>, obj: *mut PyObject) -> Option<(DynArray, c_int)> {
    if obj.is_null() {
        return None;
    }
    let (a, num) = operand(unsafe { Borrowed::from_ptr(py, obj) }.as_any())?;
    type_num(a.dtype())?;
    Some((a, num))
}

/// A Python number or a core array, as a value to write or to compute with.
enum Value {
    Number(Arg<'static>),
    Array(DynArray),
}

impl Value {
    fn arg(&self) -> Arg<'_> {
        match self {
            Value::Number(n) => *n,
            Value::Array(a) => Arg::Array(a),
        }
    }
}

/// An exact Python `int` (or `bool`) or `float`, or an array the core keeps.
unsafe fn value_of(py: Python<'_>, obj: *mut PyObject) -> Option<Value> {
    unsafe {
        if obj.is_null() {
            return None;
        }
        if ffi::PyBool_Check(obj) != 0 {
            return Some(Value::Number(Arg::Int(i64::from(obj == ffi::Py_True()))));
        }
        if let Some(i) = integer(obj) {
            return Some(Value::Number(Arg::Int(i)));
        }
        if ffi::PyFloat_CheckExact(obj) != 0 {
            return Some(Value::Number(Arg::Float(ffi::PyFloat_AsDouble(obj))));
        }
        dyn_of(py, obj).map(|(a, _)| Value::Array(a))
    }
}

/// An array of positions: an exact Python `int` as a 0-d `int64` array, or a core array.
unsafe fn index_of(py: Python<'_>, obj: *mut PyObject) -> Option<DynArray> {
    unsafe {
        match integer(obj) {
            Some(i) => DynArray::from_vec(vec![i], &[]).ok(),
            None => dyn_of(py, obj).map(|(a, _)| a),
        }
    }
}

/// A result of the core for Python; null with the error set if it cannot be given.
unsafe fn give(py: Python<'_>, a: DynArray, num: Option<c_int>, scalar: bool) -> *mut PyObject {
    CORE_CALLS.fetch_add(1, Relaxed);
    to_python(py, a, num, scalar).map_or_else(
        |e| {
            e.restore(py);
            null_mut()
        },
        Bound::into_ptr,
    )
}

unsafe fn give_none() -> *mut PyObject {
    CORE_CALLS.fetch_add(1, Relaxed);
    unsafe { ffi::Py_NewRef(ffi::Py_None()) }
}

/// How many calls the core has answered, for tests.
static CORE_CALLS: AtomicUsize = AtomicUsize::new(0);

/// How many calls of this module the core has answered: tests compare it before and after one.
#[pyfunction]
pub fn _manip_core_calls() -> usize {
    CORE_CALLS.load(Relaxed)
}

/// Results as a tuple, or null with the error set.
unsafe fn give_all(py: Python<'_>, items: Vec<DynArray>, scalar: bool) -> *mut PyObject {
    unsafe {
        let out = items
            .into_iter()
            .map(|a| give(py, a, None, scalar))
            .collect();
        tuple(out)
    }
}

/// The array `obj` itself when it is a numers array, else a numers array on its memory.
unsafe fn existing(
    py: Python<'_>,
    t: &Types,
    obj: *mut PyObject,
    a: DynArray,
    num: c_int,
) -> Output {
    unsafe {
        if ffi::Py_TYPE(obj) == t.native_type {
            CORE_CALLS.fetch_add(1, Relaxed);
            return Some(ffi::Py_NewRef(obj));
        }
        Some(give(py, a, Some(num), false))
    }
}

/// An optional axis: `None` for a missing or `None` argument.
unsafe fn axis_of(obj: *mut PyObject) -> Option<Option<isize>> {
    unsafe {
        if none_is_null(obj).is_null() {
            Some(None)
        } else {
            Some(Some(integer(obj)? as isize))
        }
    }
}

/// The length of the axis `axis` of `a`, or of the flattened array.
fn axis_len(a: &DynArray, axis: Option<isize>) -> Option<usize> {
    match axis {
        None => Some(a.len()),
        Some(ax) => Some(a.shape()[position(ax as i64, a.ndim())?]),
    }
}

fn layout_of(order: OrderOpt) -> Layout {
    match order {
        OrderOpt::C => Layout::C,
        OrderOpt::F => Layout::F,
        OrderOpt::A => Layout::A,
        OrderOpt::K => Layout::K,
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

fn dtype_of(k: Kind) -> DType {
    match k {
        Kind::Bool => DType::Bool,
        Kind::I8 => DType::I8,
        Kind::U8 => DType::U8,
        Kind::I16 => DType::I16,
        Kind::U16 => DType::U16,
        Kind::I32 => DType::I32,
        Kind::U32 => DType::U32,
        Kind::I64 => DType::I64,
        Kind::U64 => DType::U64,
        Kind::F32 => DType::F32,
        Kind::F64 => DType::F64,
    }
}

fn kind_of(d: DType) -> Option<Kind> {
    Some(match d {
        DType::Bool => Kind::Bool,
        DType::I8 => Kind::I8,
        DType::U8 => Kind::U8,
        DType::I16 => Kind::I16,
        DType::U16 => Kind::U16,
        DType::I32 => Kind::I32,
        DType::U32 => Kind::U32,
        DType::I64 => Kind::I64,
        DType::U64 => Kind::U64,
        DType::F32 => Kind::F32,
        DType::F64 => Kind::F64,
        _ => return None,
    })
}

/// The dtype asked for, with NumPy's type number, or the array's own if none is.
unsafe fn dtype_arg(
    py: Python<'_>,
    dtype_o: *mut PyObject,
    a: &DynArray,
    num: c_int,
) -> Option<(DType, c_int)> {
    unsafe {
        if none_is_null(dtype_o).is_null() {
            return Some((a.dtype(), num));
        }
        let (k, n) = parse_dtype(py, dtype_o, (Kind::F64, Kind::F64.type_num()))?;
        Some((dtype_of(k), n))
    }
}

/// Positions along an axis of length `dim`, and whether one was given as a scalar. Arrays go
/// through the core; Python ints, slices and lists as the old path reads them.
unsafe fn selector(
    py: Python<'_>,
    t: &Types,
    obj: *mut PyObject,
    dim: usize,
    allow_end: bool,
) -> Option<(Vec<usize>, bool)> {
    unsafe {
        if integer(obj).is_none()
            && ffi::PySlice_Check(obj) == 0
            && let Some((sel, _)) = dyn_of(py, obj)
        {
            if sel.ndim() == 0 {
                if !matches!(
                    sel.dtype(),
                    DType::I8
                        | DType::U8
                        | DType::I16
                        | DType::U16
                        | DType::I32
                        | DType::U32
                        | DType::I64
                ) {
                    return None;
                }
                let i = sel.astype(DType::I64).ok()?.to_vec::<i64>()?[0];
                return Some((manip_dyn::wrap_positions(&[i], dim, allow_end).ok()?, true));
            }
            return Some((manip_dyn::positions_of(&sel, dim, allow_end).ok()?, false));
        }
        parse_axis_selector(t, obj, dim, allow_end)
    }
}

/// The out array of a function that writes the exact type, or the new result.
unsafe fn give_or_store(
    py: Python<'_>,
    out_o: *mut PyObject,
    res: DynArray,
    num: Option<c_int>,
) -> Output {
    unsafe {
        let out_o = none_is_null(out_o);
        if out_o.is_null() {
            return Some(give(py, res, num, false));
        }
        let (out, _) = dyn_of(py, out_o)?;
        manip_dyn::store(&out, &res).ok()?;
        CORE_CALLS.fetch_add(1, Relaxed);
        Some(ffi::Py_NewRef(out_o))
    }
}

unsafe fn pad_native(
    py: Python<'_>,
    arr_o: *mut PyObject,
    width_o: *mut PyObject,
    mode: PadMode,
    const_o: *mut PyObject,
) -> Output {
    unsafe {
        let (a, num) = dyn_of(py, arr_o)?;
        if a.ndim() == 0 {
            return None;
        }
        let widths = parse_pairs(width_o, a.ndim())?;
        let constant = if const_o.is_null() {
            Arg::Int(0)
        } else {
            match value_of(py, const_o)? {
                Value::Number(n) => n,
                Value::Array(_) => return None,
            }
        };
        let res = manip_dyn::pad(&a, &widths, mode, constant).ok()?;
        Some(give(py, res, Some(num), false))
    }
}

unsafe fn append_native(
    py: Python<'_>,
    arr_o: *mut PyObject,
    vals_o: *mut PyObject,
    axis_o: *mut PyObject,
) -> Output {
    unsafe {
        let (a, num) = dyn_of(py, arr_o)?;
        let axis = axis_of(axis_o)?;
        let v = match value_of(py, vals_o)? {
            Value::Array(v) => v,
            Value::Number(n) => {
                let dtype =
                    numers::result_type(&[CoreOperand::Array(a.dtype()), manip_dyn::operand_of(n)])
                        .ok()?;
                manip_dyn::scalar(n, dtype).ok()?
            }
        };
        let res = manip_dyn::append(&a, &v, axis).ok()?;
        let num = (res.dtype() == a.dtype()).then_some(num);
        Some(give(py, res, num, false))
    }
}

unsafe fn delete_native(
    py: Python<'_>,
    t: &Types,
    arr_o: *mut PyObject,
    obj_o: *mut PyObject,
    axis_o: *mut PyObject,
) -> Output {
    unsafe {
        let (a, num) = dyn_of(py, arr_o)?;
        let axis = axis_of(axis_o)?;
        let (drop, _) = selector(py, t, obj_o, axis_len(&a, axis)?, false)?;
        let res = manip_dyn::delete(&a, &drop, axis).ok()?;
        Some(give(py, res, Some(num), false))
    }
}

unsafe fn insert_native(
    py: Python<'_>,
    t: &Types,
    arr_o: *mut PyObject,
    obj_o: *mut PyObject,
    vals_o: *mut PyObject,
    axis_o: *mut PyObject,
) -> Output {
    unsafe {
        let (a, num) = dyn_of(py, arr_o)?;
        let axis = axis_of(axis_o)?;
        let (at, one) = selector(py, t, obj_o, axis_len(&a, axis)?, true)?;
        let v = match value_of(py, vals_o)? {
            Value::Array(v) => v,
            Value::Number(n) => manip_dyn::scalar(n, a.dtype()).ok()?,
        };
        let res = manip_dyn::insert(&a, &at, one, &v, axis).ok()?;
        Some(give(py, res, Some(num), false))
    }
}

/// A shape: an exact Python `int`, or a list or tuple of them.
unsafe fn shape_of(obj: *mut PyObject) -> Option<Vec<usize>> {
    unsafe {
        if let Some(n) = integer(obj) {
            return Some(vec![usize::try_from(n).ok()?]);
        }
        let (is_tup, len) = seq_len(obj)?;
        let mut s = Vec::with_capacity(len);
        for i in 0..len {
            s.push(usize::try_from(integer(seq_item(obj, is_tup, i))?).ok()?);
        }
        Some(s)
    }
}

unsafe fn resize_native(py: Python<'_>, a_o: *mut PyObject, sh_o: *mut PyObject) -> Output {
    unsafe {
        let (a, num) = dyn_of(py, a_o)?;
        let shape = shape_of(sh_o)?;
        if shape.is_empty() || shape.len() > MAX_NDIM {
            return None;
        }
        let res = manip_dyn::resize(&a, &shape).ok()?;
        Some(give(py, res, Some(num), false))
    }
}

unsafe fn trim_zeros_native(
    py: Python<'_>,
    filt_o: *mut PyObject,
    front: bool,
    back: bool,
    axis_o: *mut PyObject,
) -> Output {
    unsafe {
        let (a, num) = dyn_of(py, filt_o)?;
        let n = a.ndim();
        let axes: Vec<usize> = if none_is_null(axis_o).is_null() {
            (0..n).collect()
        } else if let Some(ax) = integer(axis_o) {
            vec![position(ax, n)?]
        } else {
            let (is_tup, len) = seq_len(axis_o)?;
            let mut axes = Vec::with_capacity(len);
            for i in 0..len {
                let ax = position(integer(seq_item(axis_o, is_tup, i))?, n)?;
                if axes.contains(&ax) {
                    return None;
                }
                axes.push(ax);
            }
            axes
        };
        let res = manip_dyn::trim_zeros(&a, &axes, front, back).ok()?;
        Some(give(py, res, Some(num), false))
    }
}

unsafe fn copy_native(py: Python<'_>, a_o: *mut PyObject, order: OrderOpt) -> Output {
    unsafe {
        let (a, num) = dyn_of(py, a_o)?;
        let res = manip_dyn::copy(&a, layout_of(order)).ok()?;
        Some(give(py, res, Some(num), false))
    }
}

unsafe fn copyto_native(
    py: Python<'_>,
    dst_o: *mut PyObject,
    src_o: *mut PyObject,
    casting: Casting,
    where_o: *mut PyObject,
) -> Output {
    unsafe {
        let (dst, _) = dyn_of(py, dst_o)?;
        let src = value_of(py, src_o)?;
        let mask = match where_o.is_null() {
            true => None,
            false => Some(dyn_of(py, where_o)?.0),
        };
        manip_dyn::copyto(&dst, src.arg(), core_casting(casting), mask.as_ref()).ok()?;
        Some(give_none())
    }
}

unsafe fn fill_diagonal_native(
    py: Python<'_>,
    a_o: *mut PyObject,
    val_o: *mut PyObject,
    wrap: bool,
) -> Output {
    unsafe {
        let (a, _) = dyn_of(py, a_o)?;
        let v = value_of(py, val_o)?;
        manip_dyn::fill_diagonal(&a, v.arg(), wrap).ok()?;
        Some(give_none())
    }
}

unsafe fn fill_native(py: Python<'_>, a_o: *mut PyObject, val_o: *mut PyObject) -> Output {
    unsafe {
        let (a, _) = dyn_of(py, a_o)?;
        let v = value_of(py, val_o)?;
        manip_dyn::fill(&a, v.arg()).ok()?;
        Some(give_none())
    }
}

unsafe fn diagonal_native(
    py: Python<'_>,
    a_o: *mut PyObject,
    off_o: *mut PyObject,
    ax1_o: *mut PyObject,
    ax2_o: *mut PyObject,
) -> Output {
    unsafe {
        let (a, num) = dyn_of(py, a_o)?;
        let int_or = |o: *mut PyObject, d: i64| if o.is_null() { Some(d) } else { integer(o) };
        let res = linalg_dyn::diagonal(
            &a,
            int_or(off_o, 0)? as isize,
            int_or(ax1_o, 0)? as isize,
            int_or(ax2_o, 1)? as isize,
        )
        .ok()?;
        Some(give(py, res, Some(num), false))
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn trace_native(
    py: Python<'_>,
    a_o: *mut PyObject,
    off_o: *mut PyObject,
    ax1_o: *mut PyObject,
    ax2_o: *mut PyObject,
    dtype_o: *mut PyObject,
    out_o: *mut PyObject,
) -> Output {
    unsafe {
        if !none_is_null(out_o).is_null() {
            return None;
        }
        let (a, _) = dyn_of(py, a_o)?;
        let int_or = |o: *mut PyObject, d: i64| if o.is_null() { Some(d) } else { integer(o) };
        let (dtype, num) = if none_is_null(dtype_o).is_null() {
            (None, None)
        } else {
            let (k, n) = parse_dtype(py, dtype_o, (Kind::F64, Kind::F64.type_num()))?;
            (Some(dtype_of(k)), Some(n))
        };
        let res = linalg_dyn::trace(
            &a,
            int_or(off_o, 0)? as isize,
            int_or(ax1_o, 0)? as isize,
            int_or(ax2_o, 1)? as isize,
            dtype,
        )
        .ok()?;
        Some(give(py, res, num, true))
    }
}

unsafe fn argwhere_native(py: Python<'_>, a_o: *mut PyObject) -> Output {
    unsafe {
        let (a, _) = dyn_of(py, a_o)?;
        let res = manip_dyn::argwhere(&a).ok()?;
        Some(give(py, res, None, false))
    }
}

unsafe fn extract_native(py: Python<'_>, cond_o: *mut PyObject, arr_o: *mut PyObject) -> Output {
    unsafe {
        let (cond, _) = dyn_of(py, cond_o)?;
        let (a, num) = dyn_of(py, arr_o)?;
        let res = manip_dyn::extract(&cond, &a).ok()?;
        Some(give(py, res, Some(num), false))
    }
}

unsafe fn compress_native(
    py: Python<'_>,
    cond_o: *mut PyObject,
    a_o: *mut PyObject,
    axis_o: *mut PyObject,
    out_o: *mut PyObject,
) -> Output {
    unsafe {
        let (cond, _) = dyn_of(py, cond_o)?;
        let (a, num) = dyn_of(py, a_o)?;
        let res = manip_dyn::compress(&cond, &a, axis_of(axis_o)?).ok()?;
        give_or_store(py, out_o, res, Some(num))
    }
}

/// The arrays of a list or tuple, or the subarrays along the first axis of an array.
unsafe fn arrays_of(py: Python<'_>, obj: *mut PyObject) -> Option<Vec<DynArray>> {
    unsafe {
        if let Some((is_tup, len)) = seq_len(obj) {
            let mut out = Vec::with_capacity(len);
            for i in 0..len {
                out.push(dyn_of(py, seq_item(obj, is_tup, i))?.0);
            }
            return Some(out);
        }
        let (a, _) = dyn_of(py, obj)?;
        if a.ndim() == 0 {
            return None;
        }
        shape_dyn::unstack(&a, 0).ok()
    }
}

unsafe fn choose_native(
    py: Python<'_>,
    a_o: *mut PyObject,
    choices_o: *mut PyObject,
    out_o: *mut PyObject,
    mode_o: *mut PyObject,
) -> Output {
    unsafe {
        let idx = index_of(py, a_o)?;
        let mode = parse_index_mode(mode_o)?;
        let choices = arrays_of(py, choices_o)?;
        let res = manip_dyn::choose(&idx, &choices, mode).ok()?;
        give_or_store(py, out_o, res, None)
    }
}

unsafe fn select_native(
    py: Python<'_>,
    conds_o: *mut PyObject,
    choices_o: *mut PyObject,
    def_o: *mut PyObject,
) -> Output {
    unsafe {
        seq_len(conds_o)?;
        seq_len(choices_o)?;
        let conds = arrays_of(py, conds_o)?;
        let choices = arrays_of(py, choices_o)?;
        let default = match def_o.is_null() {
            true => Value::Number(Arg::Int(0)),
            false => value_of(py, def_o)?,
        };
        let res = manip_dyn::select(&conds, &choices, default.arg()).ok()?;
        Some(give(py, res, None, false))
    }
}

unsafe fn place_native(
    py: Python<'_>,
    arr_o: *mut PyObject,
    mask_o: *mut PyObject,
    vals_o: *mut PyObject,
) -> Output {
    unsafe {
        let (a, _) = dyn_of(py, arr_o)?;
        let (mask, _) = dyn_of(py, mask_o)?;
        let v = value_of(py, vals_o)?;
        manip_dyn::place(&a, &mask, v.arg()).ok()?;
        Some(give_none())
    }
}

unsafe fn put_native(
    py: Python<'_>,
    a_o: *mut PyObject,
    ind_o: *mut PyObject,
    v_o: *mut PyObject,
    mode_o: *mut PyObject,
) -> Output {
    unsafe {
        let (a, _) = dyn_of(py, a_o)?;
        let ind = index_of(py, ind_o)?;
        let mode = parse_index_mode(mode_o)?;
        let v = value_of(py, v_o)?;
        manip_dyn::put(&a, &ind, v.arg(), mode).ok()?;
        Some(give_none())
    }
}

unsafe fn putmask_native(
    py: Python<'_>,
    a_o: *mut PyObject,
    mask_o: *mut PyObject,
    vals_o: *mut PyObject,
) -> Output {
    unsafe {
        let (a, _) = dyn_of(py, a_o)?;
        let (mask, _) = dyn_of(py, mask_o)?;
        let v = value_of(py, vals_o)?;
        manip_dyn::putmask(&a, &mask, v.arg()).ok()?;
        Some(give_none())
    }
}

unsafe fn take_along_axis_native(
    py: Python<'_>,
    arr_o: *mut PyObject,
    idx_o: *mut PyObject,
    axis_o: *mut PyObject,
) -> Output {
    unsafe {
        let (a, num) = dyn_of(py, arr_o)?;
        let (idx, _) = dyn_of(py, idx_o)?;
        let axis = if axis_o.is_null() {
            Some(-1)
        } else {
            axis_of(axis_o)?
        };
        let res = manip_dyn::take_along_axis(&a, &idx, axis).ok()?;
        Some(give(py, res, Some(num), false))
    }
}

unsafe fn put_along_axis_native(
    py: Python<'_>,
    arr_o: *mut PyObject,
    idx_o: *mut PyObject,
    vals_o: *mut PyObject,
    axis_o: *mut PyObject,
) -> Output {
    unsafe {
        let (a, _) = dyn_of(py, arr_o)?;
        let (idx, _) = dyn_of(py, idx_o)?;
        let v = value_of(py, vals_o)?;
        let axis = integer(axis_o)? as isize;
        manip_dyn::put_along_axis(&a, &idx, v.arg(), axis).ok()?;
        Some(give_none())
    }
}

unsafe fn ravel_multi_index_native(
    py: Python<'_>,
    multi_o: *mut PyObject,
    dims_o: *mut PyObject,
    mode_o: *mut PyObject,
    order_o: *mut PyObject,
) -> Output {
    unsafe {
        let (mt, mlen) = seq_len(multi_o)?;
        let mut multi = Vec::with_capacity(mlen);
        for k in 0..mlen {
            multi.push(index_of(py, seq_item(multi_o, mt, k))?);
        }
        let dims = shape_of(dims_o)?;
        let mode = parse_index_mode(mode_o)?;
        let fortran = parse_order_cf(order_o)?;
        let res = manip_dyn::ravel_multi_index(&multi, &dims, mode, fortran).ok()?;
        Some(give(py, res, None, true))
    }
}

unsafe fn unravel_index_native(
    py: Python<'_>,
    idx_o: *mut PyObject,
    sh_o: *mut PyObject,
    order_o: *mut PyObject,
) -> Output {
    unsafe {
        let fortran = parse_order_cf(order_o)?;
        let dims = shape_of(sh_o)?;
        let idx = index_of(py, idx_o)?;
        let cols = manip_dyn::unravel_index(&idx, &dims, fortran).ok()?;
        Some(give_all(py, cols, true))
    }
}

unsafe fn ix_native(py: Python<'_>, args: &[*mut PyObject]) -> Output {
    unsafe {
        let mut arrays = Vec::with_capacity(args.len());
        for &arg in args {
            arrays.push(match seq_len(arg) {
                Some((_, 0)) => DynArray::zeros(DType::I64, &[0], numers::Order::C).ok()?,
                _ => dyn_of(py, arg)?.0,
            });
        }
        let res = manip_dyn::ix(&arrays).ok()?;
        Some(give_all(py, res, false))
    }
}

unsafe fn packbits_native(
    py: Python<'_>,
    a_o: *mut PyObject,
    axis_o: *mut PyObject,
    order_o: *mut PyObject,
) -> Output {
    unsafe {
        let (a, _) = dyn_of(py, a_o)?;
        let order = parse_bitorder(order_o)?;
        let res = manip_dyn::packbits(&a, axis_of(axis_o)?, order).ok()?;
        Some(give(py, res, None, false))
    }
}

unsafe fn unpackbits_native(
    py: Python<'_>,
    a_o: *mut PyObject,
    axis_o: *mut PyObject,
    count_o: *mut PyObject,
    order_o: *mut PyObject,
) -> Output {
    unsafe {
        let (a, _) = dyn_of(py, a_o)?;
        let order = parse_bitorder(order_o)?;
        let count = axis_of(count_o)?;
        let res = manip_dyn::unpackbits(&a, axis_of(axis_o)?, count, order).ok()?;
        Some(give(py, res, None, false))
    }
}

unsafe fn astype_native(
    py: Python<'_>,
    t: &Types,
    x_o: *mut PyObject,
    dtype_o: *mut PyObject,
    order: OrderOpt,
    casting: Casting,
    copy_flag: bool,
) -> Output {
    unsafe {
        let (a, num) = dyn_of(py, x_o)?;
        kind_of(a.dtype())?;
        let (dtype, dnum) = dtype_arg(py, dtype_o, &a, num)?;
        let layout = layout_of(order);
        if !copy_flag && dtype == a.dtype() && dnum == num && manip_dyn::in_layout(&a, layout) {
            return existing(py, t, x_o, a, num);
        }
        let res = manip_dyn::astype(&a, dtype, layout, core_casting(casting)).ok()?;
        Some(give(py, res, Some(dnum), false))
    }
}

/// `numpy.array` and its relatives for an array the core keeps.
unsafe fn to_array_native(
    py: Python<'_>,
    t: &Types,
    a_o: *mut PyObject,
    dtype_o: *mut PyObject,
    order: OrderOpt,
    copy_opt: Option<bool>,
    ndmin: usize,
) -> Output {
    unsafe {
        let (a, num) = dyn_of(py, a_o)?;
        if ndmin > MAX_NDIM {
            return None;
        }
        let (dtype, dnum) = dtype_arg(py, dtype_o, &a, num)?;
        let layout = layout_of(order);
        let b = manip_dyn::with_ndmin(&a, ndmin).ok()?;
        if copy_opt != Some(true) && dtype == a.dtype() && manip_dyn::in_layout(&b, layout) {
            if dnum == num && b.ndim() == a.ndim() {
                return existing(py, t, a_o, a, num);
            }
            return Some(give(py, b, Some(dnum), false));
        }
        if copy_opt == Some(false) {
            return None;
        }
        let res = manip_dyn::convert(&b, dtype, layout).ok()?;
        Some(give(py, res, Some(dnum), false))
    }
}
