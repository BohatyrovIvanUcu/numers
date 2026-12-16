//! Array manipulation on [`DynArray`]s: copies and casts, padding, inserting and deleting,
//! masked and indexed writes, choosing, index arithmetic and bit packing.
//!
//! The functions follow NumPy, and return an error for what they leave to it: a binding falls back
//! then. Casts from floats to integers refuse NaN, infinities and values out of range, where NumPy
//! warns, and casts from complex to real numbers refuse, where NumPy warns as well.

use crate::DynArray;
use crate::dtype::DType;
use crate::dtype::{Casting, Operand, can_cast, result_type};
use crate::error::{Error, Result};
use crate::index_dyn::{POSITION, count_nonzero, nonzero, take};
use crate::kernels::complex::Complex;
use crate::kernels::element::RawBool;
use crate::kernels::manip::{
    BitOrder, IndexMode, PadMode, fill_diagonal_raw, packbits_raw, pad_raw, put_along_axis_raw,
    ravel_multi_index_raw, resize_raw, resolve_index, take_along_axis_raw, trim_bounds,
    unpackbits_raw, unravel_index_raw,
};
use crate::kernels::shape::{broadcast_shapes, copy_strided_to};
use crate::kernels::walk::{axis_order, lines};
use crate::layout::MAX_NDIM;
use crate::layout::Order;
use crate::shape_dyn::{JoinMode, broadcast_to, cast_to, join, ravel, resolve_axis};
use crate::ufunc::{Arg, shares, write_scalar};

/// Evaluates `$body` with `$t` as the Rust type of `$dtype` (any real type).
macro_rules! with_real {
    ($dtype:expr, $t:ident => $body:expr, $else:expr) => {
        match $dtype {
            DType::Bool => {
                type $t = RawBool;
                $body
            }
            DType::I8 => {
                type $t = i8;
                $body
            }
            DType::U8 => {
                type $t = u8;
                $body
            }
            DType::I16 => {
                type $t = i16;
                $body
            }
            DType::U16 => {
                type $t = u16;
                $body
            }
            DType::I32 => {
                type $t = i32;
                $body
            }
            DType::U32 => {
                type $t = u32;
                $body
            }
            DType::I64 => {
                type $t = i64;
                $body
            }
            DType::U64 => {
                type $t = u64;
                $body
            }
            DType::F32 => {
                type $t = f32;
                $body
            }
            DType::F64 => {
                type $t = f64;
                $body
            }
            _ => $else,
        }
    };
}

/// The layout of a copy, as NumPy's `order` argument.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    /// Row-major.
    C,
    /// Column-major.
    F,
    /// Column-major if the array is Fortran-contiguous and not C-contiguous, else row-major.
    A,
    /// The order of the array's axes in memory.
    K,
}

fn is_complex(d: DType) -> bool {
    matches!(d, DType::C64 | DType::C128)
}

fn is_float(d: DType) -> bool {
    matches!(d, DType::F32 | DType::F64)
}

fn is_integer(d: DType) -> bool {
    matches!(
        d,
        DType::I8
            | DType::U8
            | DType::I16
            | DType::U16
            | DType::I32
            | DType::U32
            | DType::I64
            | DType::U64
    )
}

/// The integer types positions come in: not unsigned 64-bit ones, which NumPy does not cast to
/// `intp` safely.
fn is_index(d: DType) -> bool {
    is_integer(d) && d != DType::U64
}

/// The floats an integer type holds, as NumPy checks a cast.
fn int_bounds(d: DType) -> (f64, f64) {
    match d {
        DType::I8 => (i8::MIN as f64, i8::MAX as f64),
        DType::I16 => (i16::MIN as f64, i16::MAX as f64),
        DType::I32 => (i32::MIN as f64, i32::MAX as f64),
        DType::I64 => (i64::MIN as f64, 9223372036854774784.0),
        DType::U8 => (0.0, u8::MAX as f64),
        DType::U16 => (0.0, u16::MAX as f64),
        DType::U32 => (0.0, u32::MAX as f64),
        _ => (0.0, 18446744073709549568.0),
    }
}

/// Calls `f` with the offsets, in elements, of each element of `shape` in row-major order.
fn each<const N: usize>(shape: &[usize], strides: [&[isize]; N], mut f: impl FnMut([isize; N])) {
    let nd = shape.len();
    if nd == 0 {
        f([0; N]);
        return;
    }
    let last = shape[nd - 1] as isize;
    lines(shape, strides, |_, at| {
        for i in 0..last {
            let mut o = at;
            for (k, s) in strides.iter().enumerate() {
                o[k] += i * s[nd - 1];
            }
            f(o);
        }
    });
}

/// Whether every float of `a` casts to the integer type `to` as it is: finite and in range.
fn floats_fit(a: &DynArray, to: DType) -> bool {
    let (lo, hi) = int_bounds(to);
    let es = a.element_strides();
    let mut ok = true;
    let check = |x: f64| x.is_finite() && x >= lo && x <= hi;
    match a.dtype() {
        DType::F32 => {
            let p = a.as_ptr().cast::<f32>();
            // SAFETY: `a` was checked when made; the offsets are its elements.
            each(a.shape(), [&es[..a.ndim()]], |[o]| {
                ok &= check(unsafe { *p.offset(o) } as f64)
            });
        }
        DType::F64 => {
            let p = a.as_ptr().cast::<f64>();
            // SAFETY: as above.
            each(a.shape(), [&es[..a.ndim()]], |[o]| {
                ok &= check(unsafe { *p.offset(o) })
            });
        }
        _ => {}
    }
    ok
}

/// Whether no finite double of `a` (`float64` or `complex128`) overflows a single: NumPy warns
/// for those.
fn doubles_fit_singles(a: &DynArray) -> bool {
    let es = a.element_strides();
    let n = a.ndim();
    let mut ok = true;
    let fits = |x: f64| !x.is_finite() || (x as f32).is_finite();
    match a.dtype() {
        DType::F64 => {
            let p = a.as_ptr().cast::<f64>();
            // SAFETY: `a` was checked when made; the offsets are its elements.
            each(a.shape(), [&es[..n]], |[o]| {
                ok &= fits(unsafe { *p.offset(o) })
            });
        }
        DType::C128 => {
            let p = a.as_ptr().cast::<Complex<f64>>();
            // SAFETY: as above.
            each(a.shape(), [&es[..n]], |[o]| {
                let c = unsafe { *p.offset(o) };
                ok &= fits(c.re) && fits(c.im);
            });
        }
        _ => {}
    }
    ok
}

/// `a` as `dtype`, as `astype` with `casting="unsafe"`, but an error where NumPy would warn: for
/// NaN, infinities or values out of range cast from floats to integers, and for complex numbers
/// cast to real ones. `a` itself if it has that type already.
pub fn cast_checked(a: &DynArray, dtype: DType) -> Result<DynArray> {
    if a.dtype() == dtype {
        return Ok(a.clone());
    }
    let from = a.dtype();
    if matches!(from, DType::Opaque { .. }) || matches!(dtype, DType::Opaque { .. }) {
        return Err(Error::InvalidValue);
    }
    if is_complex(from) && !is_complex(dtype) {
        return Err(Error::InvalidValue);
    }
    if is_float(from) && is_integer(dtype) && !floats_fit(a, dtype) {
        return Err(Error::InvalidValue);
    }
    let narrows = matches!(
        (from, dtype),
        (DType::F64, DType::F32) | (DType::F64, DType::C64) | (DType::C128, DType::C64)
    );
    if narrows && !doubles_fit_singles(a) {
        return Err(Error::InvalidValue);
    }
    cast_to(a, dtype)
}

/// `value` as a 0-d array of `dtype`. A Python int must fit, as NumPy raises `OverflowError`
/// otherwise; arrays cast as [`cast_checked`].
pub fn scalar(value: Arg, dtype: DType) -> Result<DynArray> {
    match value {
        Arg::Array(a) => cast_checked(a, dtype),
        Arg::Int(_) | Arg::Float(_) if is_complex(dtype) => {
            let x = match value {
                Arg::Int(i) => i as f64,
                Arg::Float(f) => f,
                Arg::Array(_) => unreachable!(),
            };
            cast_to(&DynArray::from_vec(vec![x], &[])?, dtype)
        }
        Arg::Int(_) | Arg::Float(_) => {
            if let Arg::Float(x) = value {
                let (lo, hi) = int_bounds(dtype);
                let fits = match dtype {
                    _ if is_integer(dtype) => x.is_finite() && x >= lo && x <= hi,
                    DType::F32 => !x.is_finite() || (x as f32).is_finite(),
                    _ => true,
                };
                if !fits {
                    return Err(Error::InvalidValue);
                }
            }
            let mut slot = 0u64;
            write_scalar(value, dtype, &mut slot)?;
            let out = DynArray::zeros(dtype, &[], Order::C)?;
            // SAFETY: `slot` holds one element of `dtype`; `out` is new and has room for one.
            unsafe {
                out.as_ptr()
                    .copy_from_nonoverlapping((&raw const slot).cast::<u8>(), dtype.size())
            };
            Ok(out)
        }
    }
}

/// The type of a Python number or an array for [`result_type`].
pub fn operand_of(a: Arg) -> Operand {
    match a {
        Arg::Array(x) => Operand::Array(x.dtype()),
        Arg::Int(i) => Operand::Int(i as i128),
        Arg::Float(f) => Operand::Float(f),
    }
}

/// `a` itself if it is C-contiguous, else a C-contiguous copy.
fn contiguous(a: &DynArray) -> DynArray {
    if a.is_c_contiguous() {
        a.clone()
    } else {
        a.copy(Order::C)
    }
}

/// `x`, or a copy of it if it may overlap `dst`, which is about to be written.
fn apart(dst: &DynArray, x: &DynArray) -> DynArray {
    if shares(dst, x) {
        x.copy(Order::C)
    } else {
        x.clone()
    }
}

/// An error unless `a` can be written element by element: writeable, and no element twice.
fn writable(a: &DynArray) -> Result<()> {
    let repeats = (0..a.ndim()).any(|i| a.shape()[i] > 1 && a.strides()[i] == 0);
    if !a.is_writeable() || repeats {
        return Err(Error::InvalidValue);
    }
    Ok(())
}

/// Copies `src` into `dst` of the same type and shape. They must not overlap.
fn copy_bytes(dst: &DynArray, src: &DynArray) -> Result<()> {
    if dst.dtype() != src.dtype() || dst.shape() != src.shape() {
        return Err(Error::ShapeMismatch);
    }
    if dst.is_empty() {
        return Ok(());
    }
    let (sd, ss) = (dst.element_strides(), src.element_strides());
    let n = dst.ndim();
    // SAFETY: both arrays were checked when made, have the same shape and type, and do not
    // overlap.
    unsafe {
        copy_strided_to(
            dst.shape(),
            (src.as_ptr().cast_const(), &ss[..n]),
            (dst.as_ptr(), &sd[..n]),
            dst.dtype().size(),
        )
    };
    Ok(())
}

/// Writes `res` into `out`, NumPy's `out=` argument of a function that wants the exact type.
pub fn store(out: &DynArray, res: &DynArray) -> Result<()> {
    writable(out)?;
    if out.dtype() != res.dtype() || out.shape() != res.shape() {
        return Err(Error::InvalidValue);
    }
    copy_bytes(out, &apart(out, res))
}

/// The positions along an axis of length `dim` that `at` names, negative ones from the end, as
/// `delete` and `insert` take them. `allow_end` lets `dim` itself through, as in `insert`.
pub fn wrap_positions(at: &[i64], dim: usize, allow_end: bool) -> Result<Vec<usize>> {
    let limit = dim + usize::from(allow_end);
    at.iter()
        .map(|&i| {
            let p = if i < 0 { i + dim as i64 } else { i };
            usize::try_from(p)
                .ok()
                .filter(|&p| p < limit)
                .ok_or(Error::IndexOutOfRange {
                    index: i as isize,
                    len: dim,
                })
        })
        .collect()
}

/// The positions a 1-D array names along an axis of length `dim`: the true ones of a boolean mask
/// of that length, or integers as [`wrap_positions`].
pub fn positions_of(sel: &DynArray, dim: usize, allow_end: bool) -> Result<Vec<usize>> {
    if sel.ndim() != 1 {
        return Err(Error::InvalidValue);
    }
    if sel.dtype() == DType::Bool {
        if sel.shape()[0] != dim {
            return Err(Error::ShapeMismatch);
        }
        let flags = sel.to_vec::<RawBool>().ok_or(Error::InvalidValue)?;
        return Ok((0..dim).filter(|&k| bool::from(flags[k])).collect());
    }
    if !is_index(sel.dtype()) {
        return Err(Error::InvalidValue);
    }
    let at = sel
        .astype(DType::I64)?
        .to_vec::<i64>()
        .ok_or(Error::InvalidValue)?;
    wrap_positions(&at, dim, allow_end)
}

/// Integers of an index array as `i64`s in row-major order. Floats, booleans and unsigned 64-bit
/// integers are refused, as NumPy does not cast them to positions safely.
fn indices(a: &DynArray) -> Result<Vec<i64>> {
    if !is_index(a.dtype()) {
        return Err(Error::InvalidValue);
    }
    a.astype(DType::I64)?
        .to_vec::<i64>()
        .ok_or(Error::InvalidValue)
}

// Copies and casts

/// The axes of `a`, outermost first, in the memory of a copy laid out as `layout`.
fn layout_axes(a: &DynArray, layout: Layout) -> Vec<usize> {
    let n = a.ndim();
    let fortran = match layout {
        Layout::C => false,
        Layout::F => true,
        Layout::A => a.is_f_contiguous() && !a.is_c_contiguous(),
        Layout::K => return axis_order(n, &[&a.strides()[..n]])[..n].to_vec(),
    };
    if fortran {
        (0..n).rev().collect()
    } else {
        (0..n).collect()
    }
}

/// A copy of `a` as `dtype` in a new storage laid out as `layout`, cast as [`cast_checked`].
pub fn convert(a: &DynArray, dtype: DType, layout: Layout) -> Result<DynArray> {
    let axes = layout_axes(a, layout);
    let src = a.permute(&axes)?;
    let out = if dtype == a.dtype() {
        src.copy(Order::C)
    } else {
        let cast = cast_checked(&src, dtype)?;
        if cast.is_c_contiguous() && !shares(&cast, a) {
            cast
        } else {
            cast.copy(Order::C)
        }
    };
    let mut back = vec![0; axes.len()];
    for (i, &ax) in axes.iter().enumerate() {
        back[ax] = i;
    }
    out.permute(&back)
}

/// `numpy.copy(a, order)`: a copy in a new storage laid out as `layout`.
pub fn copy(a: &DynArray, layout: Layout) -> Result<DynArray> {
    convert(a, a.dtype(), layout)
}

/// `a.astype(dtype, order, casting)` as a new array; an error for a cast that `casting` refuses.
pub fn astype(a: &DynArray, dtype: DType, layout: Layout, casting: Casting) -> Result<DynArray> {
    if !can_cast(a.dtype(), dtype, casting) {
        return Err(Error::InvalidValue);
    }
    convert(a, dtype, layout)
}

/// Whether `a` is laid out as `layout` asks already, so that it need not be copied.
pub fn in_layout(a: &DynArray, layout: Layout) -> bool {
    match layout {
        Layout::C => a.is_c_contiguous(),
        Layout::F => a.is_f_contiguous(),
        Layout::A | Layout::K => true,
    }
}

/// `a` with `ndmin` dimensions at least, ones prepended, as `numpy.array(ndmin=)`. Nothing is copied.
pub fn with_ndmin(a: &DynArray, ndmin: usize) -> Result<DynArray> {
    let n = a.ndim();
    if n >= ndmin {
        return Ok(a.clone());
    }
    if ndmin > MAX_NDIM {
        return Err(Error::TooManyDims(ndmin));
    }
    let mut shape = vec![1; ndmin - n];
    shape.extend_from_slice(a.shape());
    let mut strides = vec![0; ndmin - n];
    strides.extend_from_slice(a.strides());
    a.view(0, &shape, &strides)
}

/// `numpy.copyto(dst, src, casting, where)`.
pub fn copyto(dst: &DynArray, src: Arg, casting: Casting, mask: Option<&DynArray>) -> Result<()> {
    writable(dst)?;
    let src = match src {
        Arg::Array(s) => {
            if !can_cast(s.dtype(), dst.dtype(), casting) {
                return Err(Error::InvalidValue);
            }
            cast_checked(&apart(dst, s), dst.dtype())?
        }
        Arg::Float(_)
            if casting != Casting::Unsafe && !is_float(dst.dtype()) && !is_complex(dst.dtype()) =>
        {
            return Err(Error::InvalidValue);
        }
        Arg::Int(_) if casting != Casting::Unsafe && dst.dtype() == DType::Bool => {
            return Err(Error::InvalidValue);
        }
        number => scalar(number, dst.dtype())?,
    };
    let src = broadcast_to(&src, dst.shape())?;
    let Some(mask) = mask else {
        return copy_bytes(dst, &src);
    };
    if mask.dtype() != DType::Bool {
        return Err(Error::InvalidValue);
    }
    let mask = broadcast_to(&apart(dst, mask), dst.shape())?;
    let n = dst.ndim();
    let (sd, ss, sm) = (
        dst.element_strides(),
        src.element_strides(),
        mask.element_strides(),
    );
    let size = dst.dtype().size() as isize;
    let (d, s, m) = (dst.as_ptr(), src.as_ptr(), mask.as_ptr().cast::<RawBool>());
    each(
        dst.shape(),
        [&sd[..n], &ss[..n], &sm[..n]],
        |[od, os, om]| {
            // SAFETY: the offsets are elements of the three arrays, which have one shape; `dst` is
            // writeable and overlaps neither of the others.
            unsafe {
                if bool::from(*m.offset(om)) {
                    d.offset(od * size)
                        .copy_from_nonoverlapping(s.offset(os * size), size as usize);
                }
            }
        },
    );
    Ok(())
}

/// `a.fill(value)`.
pub fn fill(a: &DynArray, value: Arg) -> Result<()> {
    if let Arg::Array(v) = value
        && v.ndim() != 0
    {
        return Err(Error::InvalidValue);
    }
    copyto(a, value, Casting::Unsafe, None)
}

/// `numpy.fill_diagonal(a, val, wrap)`, `val` repeated along the diagonal.
pub fn fill_diagonal(a: &DynArray, val: Arg, wrap: bool) -> Result<()> {
    let shape = a.shape();
    if a.ndim() < 2 || (a.ndim() > 2 && shape.windows(2).any(|w| w[0] != w[1])) {
        return Err(Error::InvalidValue);
    }
    writable(a)?;
    let v = match val {
        Arg::Array(v) => contiguous(&cast_checked(&apart(a, v), a.dtype())?),
        number => scalar(number, a.dtype())?,
    };
    if v.is_empty() {
        return Err(Error::InvalidValue);
    }
    // SAFETY: `a` is writeable with no element twice; `v` holds `v.len()` contiguous elements of its
    // type and does not overlap it.
    unsafe {
        fill_diagonal_raw(
            shape,
            a.as_ptr(),
            a.strides(),
            v.as_ptr(),
            v.len(),
            a.dtype().size(),
            wrap,
        )
    };
    Ok(())
}

// Shapes

/// `numpy.pad(a, widths, mode)`, with `constant` on both sides of every axis in mode `"constant"`.
pub fn pad(
    a: &DynArray,
    widths: &[(usize, usize)],
    mode: PadMode,
    constant: Arg,
) -> Result<DynArray> {
    let n = a.ndim();
    if n == 0 || widths.len() != n {
        return Err(Error::InvalidValue);
    }
    let fill = scalar(constant, a.dtype())?;
    let mut out_shape = Vec::with_capacity(n);
    for (&dim, &(before, after)) in a.shape().iter().zip(widths) {
        out_shape.push(
            dim.checked_add(before)
                .and_then(|x| x.checked_add(after))
                .ok_or(Error::InvalidValue)?,
        );
    }
    let out = DynArray::zeros(a.dtype(), &out_shape, Order::C)?;
    let c = fill.as_ptr().cast_const();
    let constants = vec![(c, c); n];
    let es = a.element_strides();
    // SAFETY: `a` was checked when made; `out` is new, C-contiguous and of `out_shape`; `fill`
    // holds one element of the type.
    unsafe {
        pad_raw(
            a.shape(),
            a.as_ptr(),
            &es[..n],
            widths,
            &out_shape,
            out.as_ptr(),
            mode,
            &constants,
            a.dtype().size(),
        )
    };
    Ok(out)
}

/// `numpy.append(a, values, axis)`.
pub fn append(a: &DynArray, values: &DynArray, axis: Option<isize>) -> Result<DynArray> {
    match axis {
        None => join(
            &[&ravel(a, Order::C)?, &ravel(values, Order::C)?],
            JoinMode::Concatenate(Some(0)),
        ),
        Some(ax) => join(&[a, values], JoinMode::Concatenate(Some(ax))),
    }
}

/// Whether NumPy keeps Fortran order in `insert` and `delete`: Fortran- and not C-contiguous.
fn fortran_only(a: &DynArray) -> bool {
    a.is_f_contiguous() && !a.is_c_contiguous()
}

/// `numpy.delete(a, drop, axis)`: `drop` holds positions along the axis, or along the flattened
/// array for `axis=None`.
pub fn delete(a: &DynArray, drop: &[usize], axis: Option<isize>) -> Result<DynArray> {
    let (src, ax) = match axis {
        None => (ravel(a, Order::C)?, 0),
        Some(ax) => (a.clone(), resolve_axis(ax, a.ndim())?),
    };
    let dim = src.shape()[ax];
    let mut keep = vec![true; dim];
    for &i in drop {
        *keep.get_mut(i).ok_or(Error::IndexOutOfRange {
            index: i as isize,
            len: dim,
        })? = false;
    }
    let at: Vec<usize> = (0..dim).filter(|&i| keep[i]).collect();
    if fortran_only(&src) {
        // Fortran order is row-major order of the reversed axes.
        let n = src.ndim();
        return Ok(take(&src.t(), &at, &[at.len()], Some((n - 1 - ax) as isize))?.t());
    }
    take(&src, &at, &[at.len()], Some(ax as isize))
}

/// `numpy.insert(a, at, values, axis)`: `at` holds sorted positions along the axis (or the
/// flattened array), and `one` tells a single position given as a scalar, before which all of
/// `values` go along the axis.
pub fn insert(
    a: &DynArray,
    at: &[usize],
    one: bool,
    values: &DynArray,
    axis: Option<isize>,
) -> Result<DynArray> {
    let (src, ax) = match axis {
        None => (ravel(a, Order::C)?, 0),
        Some(ax) => (a.clone(), resolve_axis(ax, a.ndim())?),
    };
    let n = src.ndim();
    let dim = src.shape()[ax];
    if at.iter().any(|&i| i > dim) || (one && at.len() != 1) {
        return Err(Error::InvalidValue);
    }
    if !one && at.windows(2).any(|w| w[0] > w[1]) {
        return Err(Error::InvalidValue);
    }
    let mut v = cast_checked(values, src.dtype())?;
    if one {
        // NumPy gives `values` the array's dimensions and moves its first axis to `ax`.
        let k = n.checked_sub(v.ndim()).ok_or(Error::InvalidValue)?;
        let mut shape = vec![1; k];
        shape.extend_from_slice(v.shape());
        let mut strides = vec![0; k];
        strides.extend_from_slice(v.strides());
        shape[..=ax].rotate_left(1);
        strides[..=ax].rotate_left(1);
        v = v.view(0, &shape, &strides)?;
    }
    let count = if one { v.shape()[ax] } else { at.len() };
    let fits = v.ndim() == 0
        || (one && axis.is_some())
        || (!one && axis.is_some() && v.ndim() <= n)
        || (axis.is_none() && v.ndim() == 1 && v.shape()[0] == count);
    if !fits {
        return Err(Error::InvalidValue);
    }
    let mut out_shape = src.shape().to_vec();
    out_shape[ax] = dim.checked_add(count).ok_or(Error::InvalidValue)?;
    let mut val_shape = out_shape.clone();
    val_shape[ax] = count;
    let v = broadcast_to(&v, &val_shape)?;
    let order = if axis.is_some() && fortran_only(&src) {
        Order::F
    } else {
        Order::C
    };
    let out = DynArray::zeros(src.dtype(), &out_shape, order)?;
    if out.is_empty() {
        return Ok(out);
    }
    // Where each slice of the result along the axis comes from: the array, or the values.
    let mut from = Vec::with_capacity(out_shape[ax]);
    if one {
        from.extend((0..at[0]).map(|i| (true, i)));
        from.extend((0..count).map(|j| (false, j)));
        from.extend((at[0]..dim).map(|i| (true, i)));
    } else {
        let mut next = 0;
        for i in 0..=dim {
            while next < at.len() && at[next] == i {
                from.push((false, next));
                next += 1;
            }
            if i < dim {
                from.push((true, i));
            }
        }
    }
    for (k, (ours, i)) in from.into_iter().enumerate() {
        let part = if ours { &src } else { &v };
        copy_bytes(&out.slice(ax, k, 1, 1)?, &part.slice(ax, i, 1, 1)?)?;
    }
    Ok(out)
}

/// `numpy.resize(a, shape)`: the elements of `a` repeated in row-major order to fill `shape`.
pub fn resize(a: &DynArray, shape: &[usize]) -> Result<DynArray> {
    let out = DynArray::zeros(a.dtype(), shape, Order::C)?;
    let es = a.element_strides();
    // SAFETY: `a` was checked when made; `out` is new and holds `out.len()` contiguous elements.
    unsafe {
        resize_raw(
            a.shape(),
            a.as_ptr(),
            &es[..a.ndim()],
            out.as_ptr(),
            out.len(),
            a.dtype().size(),
        )
    };
    Ok(out)
}

/// `numpy.trim_zeros(a, trim, axis)`: a view without the zeros at the front and/or back of `axes`.
pub fn trim_zeros(a: &DynArray, axes: &[usize], front: bool, back: bool) -> Result<DynArray> {
    let n = a.ndim();
    if n == 0 || axes.iter().any(|&ax| ax >= n) {
        return Err(Error::InvalidValue);
    }
    let es = a.element_strides();
    let bounds = with_real!(a.dtype(), T => {
        // SAFETY: `a` was checked when made and holds `T`s.
        unsafe { trim_bounds::<T>(a.shape(), (a.as_ptr().cast(), &es[..n]), axes, front, back) }
    }, return Err(Error::InvalidValue));
    let mut shape = Vec::with_capacity(n);
    let mut delta = 0isize;
    for (d, &(s, e)) in bounds.iter().enumerate() {
        shape.push(e.saturating_sub(s));
        if e > s {
            delta += s as isize * a.strides()[d];
        }
    }
    a.view(delta, &shape, &a.strides()[..n])
}

// Selection

/// `numpy.argwhere(a)`: the positions of the true elements, one row each.
pub fn argwhere(a: &DynArray) -> Result<DynArray> {
    if a.ndim() == 0 {
        return DynArray::zeros(POSITION, &[count_nonzero(a)?, 0], Order::C);
    }
    let cols = nonzero(a)?;
    let refs: Vec<&DynArray> = cols.iter().collect();
    join(&refs, JoinMode::Stack(1))
}

/// The true positions of a 1-D condition, as `compress` and `extract` read it.
fn true_positions(cond: &DynArray) -> Result<Vec<usize>> {
    let flags = cond
        .astype(DType::Bool)?
        .to_vec::<RawBool>()
        .ok_or(Error::InvalidValue)?;
    Ok((0..flags.len()).filter(|&i| bool::from(flags[i])).collect())
}

/// `numpy.compress(cond, a, axis)`.
pub fn compress(cond: &DynArray, a: &DynArray, axis: Option<isize>) -> Result<DynArray> {
    if cond.ndim() != 1 {
        return Err(Error::InvalidValue);
    }
    let (src, ax) = match axis {
        None => (ravel(a, Order::C)?, 0),
        Some(ax) => (a.clone(), resolve_axis(ax, a.ndim())?),
    };
    if cond.shape()[0] > src.shape()[ax] {
        return Err(Error::InvalidValue);
    }
    let at = true_positions(cond)?;
    take(&src, &at, &[at.len()], Some(ax as isize))
}

/// `numpy.extract(cond, a)`, for a condition as long as the array.
pub fn extract(cond: &DynArray, a: &DynArray) -> Result<DynArray> {
    if cond.len() != a.len() {
        return Err(Error::InvalidValue);
    }
    let at = true_positions(&ravel(cond, Order::C)?)?;
    take(&ravel(a, Order::C)?, &at, &[at.len()], Some(0))
}

/// The broadcast shape of `arrays`, and their element strides in it.
fn broadcast_all(arrays: &[&DynArray]) -> Result<(Vec<usize>, Vec<[isize; MAX_NDIM]>)> {
    let shapes: Vec<&[usize]> = arrays.iter().map(|a| a.shape()).collect();
    let shape = broadcast_shapes(&shapes)?;
    let strides = arrays
        .iter()
        .map(|a| Ok(broadcast_to(a, &shape)?.element_strides_buf()))
        .collect::<Result<_>>()?;
    Ok((shape, strides))
}

/// Calls `f` with each multi-index of `shape` in row-major order.
fn each_index(shape: &[usize], mut f: impl FnMut(&[usize])) {
    if shape.contains(&0) {
        return;
    }
    let mut index = vec![0; shape.len()];
    loop {
        f(&index);
        let mut d = shape.len();
        loop {
            if d == 0 {
                return;
            }
            d -= 1;
            index[d] += 1;
            if index[d] < shape[d] {
                break;
            }
            index[d] = 0;
        }
    }
}

fn dot(index: &[usize], strides: &[isize]) -> isize {
    index
        .iter()
        .zip(strides)
        .map(|(&i, &s)| i as isize * s)
        .sum()
}

/// `numpy.choose(idx, choices, mode)`.
pub fn choose(idx: &DynArray, choices: &[DynArray], mode: IndexMode) -> Result<DynArray> {
    if choices.is_empty() || !is_index(idx.dtype()) {
        return Err(Error::InvalidValue);
    }
    let types: Vec<Operand> = choices.iter().map(|c| Operand::Array(c.dtype())).collect();
    let dtype = result_type(&types)?;
    let idx = idx.astype(DType::I64)?;
    let cast = choices
        .iter()
        .map(|c| cast_checked(c, dtype))
        .collect::<Result<Vec<_>>>()?;
    let mut all = vec![&idx];
    all.extend(cast.iter());
    let (shape, strides) = broadcast_all(&all)?;
    if shape.is_empty() {
        return Err(Error::InvalidValue);
    }
    let out = DynArray::zeros(dtype, &shape, Order::C)?;
    let size = dtype.size();
    let mut k = 0;
    let mut bad = false;
    let ip = idx.as_ptr().cast::<i64>();
    each_index(&shape, |index| {
        if bad {
            return;
        }
        // SAFETY: the offsets are elements of the broadcast arrays; `out` is new and C-contiguous.
        unsafe {
            let raw = *ip.offset(dot(index, &strides[0]));
            let Ok(c) = resolve_index(raw, cast.len(), mode) else {
                bad = true;
                return;
            };
            let from = cast[c]
                .as_ptr()
                .offset(dot(index, &strides[c + 1]) * size as isize);
            out.as_ptr()
                .add(k * size)
                .copy_from_nonoverlapping(from, size);
        }
        k += 1;
    });
    if bad {
        return Err(Error::InvalidValue);
    }
    Ok(out)
}

/// `numpy.select(conds, choices, default)`, for boolean conditions.
pub fn select(conds: &[DynArray], choices: &[DynArray], default: Arg) -> Result<DynArray> {
    if conds.is_empty() || conds.len() != choices.len() {
        return Err(Error::InvalidValue);
    }
    if conds.iter().any(|c| c.dtype() != DType::Bool) {
        return Err(Error::InvalidValue);
    }
    let mut types: Vec<Operand> = choices.iter().map(|c| Operand::Array(c.dtype())).collect();
    types.push(operand_of(default));
    let dtype = result_type(&types)?;
    let default = scalar(default, dtype)?;
    let cast = choices
        .iter()
        .map(|c| cast_checked(c, dtype))
        .collect::<Result<Vec<_>>>()?;
    let mut all: Vec<&DynArray> = conds.iter().collect();
    all.extend(cast.iter());
    all.push(&default);
    let (shape, strides) = broadcast_all(&all)?;
    if shape.is_empty() {
        return Err(Error::InvalidValue);
    }
    let out = DynArray::zeros(dtype, &shape, Order::C)?;
    let size = dtype.size();
    let n = conds.len();
    let mut k = 0;
    each_index(&shape, |index| {
        // SAFETY: the offsets are elements of the broadcast arrays; `out` is new and C-contiguous.
        unsafe {
            let hit = (0..n).find(|&c| {
                bool::from(
                    *conds[c]
                        .as_ptr()
                        .cast::<RawBool>()
                        .offset(dot(index, &strides[c])),
                )
            });
            let from = match hit {
                Some(c) => cast[c]
                    .as_ptr()
                    .offset(dot(index, &strides[n + c]) * size as isize),
                None => default.as_ptr(),
            };
            out.as_ptr()
                .add(k * size)
                .copy_from_nonoverlapping(from, size);
        }
        k += 1;
    });
    Ok(out)
}

/// The values to write into `a`, flattened and cast to its type, apart from it.
fn values_for(a: &DynArray, vals: Arg) -> Result<DynArray> {
    let v = match vals {
        Arg::Array(v) => cast_checked(&apart(a, v), a.dtype())?,
        number => scalar(number, a.dtype())?,
    };
    Ok(contiguous(&ravel(&v, Order::C)?))
}

/// `numpy.place(arr, mask, vals)`: the true elements of `mask` get `vals` in turn, repeated.
pub fn place(a: &DynArray, mask: &DynArray, vals: Arg) -> Result<()> {
    writable(a)?;
    if mask.shape() != a.shape() {
        return Err(Error::ShapeMismatch);
    }
    let mask = apart(a, mask).astype(DType::Bool)?;
    let v = values_for(a, vals)?;
    let n = a.ndim();
    let (sa, sm) = (a.element_strides(), mask.element_strides());
    let size = a.dtype().size();
    let (ap, mp) = (a.as_ptr(), mask.as_ptr().cast::<RawBool>());
    if v.is_empty() && count_nonzero(&mask)? > 0 {
        return Err(Error::InvalidValue);
    }
    let mut k = 0;
    each(a.shape(), [&sa[..n], &sm[..n]], |[oa, om]| {
        // SAFETY: the offsets are elements of `a` and `mask`; `a` is writeable with no element
        // twice; `v` is contiguous, not empty when used, and apart from `a`.
        unsafe {
            if bool::from(*mp.offset(om)) {
                ap.offset(oa * size as isize)
                    .copy_from_nonoverlapping(v.as_ptr().add((k % v.len()) * size), size);
                k += 1;
            }
        }
    });
    Ok(())
}

/// The byte offset of the element at flat position `pos` (row-major) of `a`.
fn flat_offset(a: &DynArray, mut pos: usize) -> isize {
    let mut off = 0;
    for d in (0..a.ndim()).rev() {
        let len = a.shape()[d];
        off += (pos % len) as isize * a.strides()[d];
        pos /= len;
    }
    off
}

/// `numpy.put(a, ind, vals, mode)`: flat positions `ind` of `a` get `vals` in turn, repeated.
pub fn put(a: &DynArray, ind: &DynArray, vals: Arg, mode: IndexMode) -> Result<()> {
    writable(a)?;
    let ind = indices(ind)?;
    let v = values_for(a, vals)?;
    if !ind.is_empty() && v.is_empty() {
        return Err(Error::InvalidValue);
    }
    let total = a.len();
    let at = ind
        .iter()
        .map(|&i| {
            let i = if mode == IndexMode::Raise && i < 0 {
                i + total as i64
            } else {
                i
            };
            resolve_index(i, total, mode).map_err(|_| Error::IndexOutOfRange {
                index: i as isize,
                len: total,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let size = a.dtype().size();
    for (k, &pos) in at.iter().enumerate() {
        // SAFETY: `pos < total`, so the offset is an element of `a`, which is writeable; `v` is
        // contiguous, not empty, and apart from `a`.
        unsafe {
            a.as_ptr()
                .offset(flat_offset(a, pos))
                .copy_from_nonoverlapping(v.as_ptr().add((k % v.len()) * size), size);
        }
    }
    Ok(())
}

/// `numpy.putmask(a, mask, vals)`: where `mask` is true, the element at flat position `i` gets
/// `vals[i % len(vals)]`.
pub fn putmask(a: &DynArray, mask: &DynArray, vals: Arg) -> Result<()> {
    writable(a)?;
    let mask = if mask.ndim() == 0 {
        broadcast_to(mask, a.shape())?
    } else if mask.shape() == a.shape() {
        mask.clone()
    } else {
        return Err(Error::ShapeMismatch);
    };
    let mask = apart(a, &mask).astype(DType::Bool)?;
    let v = values_for(a, vals)?;
    if !a.is_empty() && v.is_empty() {
        return Err(Error::InvalidValue);
    }
    let n = a.ndim();
    let (sa, sm) = (a.element_strides(), mask.element_strides());
    let size = a.dtype().size();
    let (ap, mp) = (a.as_ptr(), mask.as_ptr().cast::<RawBool>());
    let mut k = 0;
    each(a.shape(), [&sa[..n], &sm[..n]], |[oa, om]| {
        // SAFETY: as in `place`.
        unsafe {
            if bool::from(*mp.offset(om)) {
                ap.offset(oa * size as isize)
                    .copy_from_nonoverlapping(v.as_ptr().add((k % v.len()) * size), size);
            }
        }
        k += 1;
    });
    Ok(())
}

/// `numpy.take_along_axis(a, idx, axis)`; `None` takes from the flattened array with a 1-D `idx`.
pub fn take_along_axis(a: &DynArray, idx: &DynArray, axis: Option<isize>) -> Result<DynArray> {
    if !is_index(idx.dtype()) {
        return Err(Error::InvalidValue);
    }
    let (src, ax) = match axis {
        None if idx.ndim() == 1 => (ravel(a, Order::C)?, 0),
        None => return Err(Error::InvalidValue),
        Some(ax) => (a.clone(), resolve_axis(ax, a.ndim())?),
    };
    let n = src.ndim();
    if idx.ndim() != n {
        return Err(Error::ShapeMismatch);
    }
    let (sh, ih) = (src.shape(), idx.shape());
    let mut out_shape = Vec::with_capacity(n);
    for d in 0..n {
        out_shape.push(if d == ax || sh[d] == 1 {
            ih[d]
        } else if ih[d] == sh[d] || ih[d] == 1 {
            sh[d]
        } else {
            return Err(Error::ShapeMismatch);
        });
    }
    let idx = idx.astype(DType::I64)?;
    let out = DynArray::zeros(src.dtype(), &out_shape, Order::C)?;
    if out.is_empty() {
        return Ok(out);
    }
    let (sa, si) = (src.element_strides(), idx.element_strides());
    let (mut ab, mut ib) = ([0isize; MAX_NDIM], [0isize; MAX_NDIM]);
    for d in 0..n {
        let spread = d != ax && out_shape[d] != 1;
        ab[d] = if spread && sh[d] == 1 { 0 } else { sa[d] };
        ib[d] = if spread && idx.shape()[d] == 1 {
            0
        } else {
            si[d]
        };
    }
    // SAFETY: the strides broadcast both arrays to `out_shape` off the axis; positions on it are
    // checked against its length; `out` is new and C-contiguous.
    let ok = unsafe {
        take_along_axis_raw(
            &out_shape,
            ax,
            sh[ax],
            (src.as_ptr().cast_const(), &ab[..n]),
            (idx.as_ptr().cast_const().cast(), &ib[..n]),
            out.as_ptr(),
            src.dtype().size(),
        )
    };
    if !ok {
        return Err(Error::InvalidValue);
    }
    Ok(out)
}

/// `numpy.put_along_axis(a, idx, vals, axis)` for an axis.
pub fn put_along_axis(a: &DynArray, idx: &DynArray, vals: Arg, axis: isize) -> Result<()> {
    writable(a)?;
    if !is_index(idx.dtype()) {
        return Err(Error::InvalidValue);
    }
    let n = a.ndim();
    let ax = resolve_axis(axis, n)?;
    if idx.ndim() != n {
        return Err(Error::ShapeMismatch);
    }
    let (sh, ih) = (a.shape(), idx.shape());
    let mut shape = Vec::with_capacity(n);
    for d in 0..n {
        shape.push(if d == ax {
            ih[d]
        } else if ih[d] == sh[d] || ih[d] == 1 {
            sh[d]
        } else {
            return Err(Error::ShapeMismatch);
        });
    }
    let idx = apart(a, idx).astype(DType::I64)?;
    let v = match vals {
        Arg::Array(v) => cast_checked(&apart(a, v), a.dtype())?,
        number => scalar(number, a.dtype())?,
    };
    let v = broadcast_to(&v, &shape)?;
    let (sa, si, sv) = (
        a.element_strides(),
        idx.element_strides(),
        v.element_strides(),
    );
    let mut ib = [0isize; MAX_NDIM];
    for d in 0..n {
        ib[d] = if d != ax && ih[d] == 1 && shape[d] != 1 {
            0
        } else {
            si[d]
        };
    }
    // SAFETY: `a` is writeable with no element twice; `idx` and `v` are apart from it and
    // broadcast to `shape`; positions are checked against the axis length.
    let ok = unsafe {
        put_along_axis_raw(
            &shape,
            ax,
            sh[ax],
            (a.as_ptr(), &sa[..n]),
            (idx.as_ptr().cast_const().cast(), &ib[..n]),
            (v.as_ptr().cast_const(), &sv[..n]),
            a.dtype().size(),
        )
    };
    if !ok {
        return Err(Error::InvalidValue);
    }
    Ok(())
}

// Index arithmetic

/// `numpy.ravel_multi_index(multi, dims, mode, order)`: flat positions, as `int64`.
pub fn ravel_multi_index(
    multi: &[DynArray],
    dims: &[usize],
    mode: IndexMode,
    fortran: bool,
) -> Result<DynArray> {
    if multi.len() != dims.len() || dims.is_empty() {
        return Err(Error::InvalidValue);
    }
    let refs: Vec<&DynArray> = multi.iter().collect();
    let (shape, _) = broadcast_all(&refs)?;
    let coords = multi
        .iter()
        .map(|m| indices(&broadcast_to(m, &shape)?))
        .collect::<Result<Vec<_>>>()?;
    let slices: Vec<&[i64]> = coords.iter().map(Vec::as_slice).collect();
    let mut out = vec![0i64; shape.iter().product()];
    ravel_multi_index_raw(&slices, dims, mode, fortran, &mut out)
        .map_err(|_| Error::InvalidValue)?;
    DynArray::from_vec(out, &shape)
}

/// `numpy.unravel_index(idx, dims, order)`: one `int64` array of `idx`'s shape per dimension.
pub fn unravel_index(idx: &DynArray, dims: &[usize], fortran: bool) -> Result<Vec<DynArray>> {
    if dims.is_empty() {
        return Err(Error::InvalidValue);
    }
    let flat = indices(idx)?;
    let mut cols = vec![Vec::new(); dims.len()];
    unravel_index_raw(&flat, dims, fortran, &mut cols).map_err(|_| Error::InvalidValue)?;
    cols.into_iter()
        .map(|c| DynArray::from_vec(c, idx.shape()))
        .collect()
}

/// `numpy.ix_(*arrays)` for 1-D arrays: each one along its own axis of an open mesh.
pub fn ix(arrays: &[DynArray]) -> Result<Vec<DynArray>> {
    let n = arrays.len();
    if n > MAX_NDIM {
        return Err(Error::TooManyDims(n));
    }
    arrays
        .iter()
        .enumerate()
        .map(|(ax, a)| {
            if a.ndim() != 1 {
                return Err(Error::InvalidValue);
            }
            let col = if a.dtype() == DType::Bool {
                nonzero(a)?.pop().ok_or(Error::InvalidValue)?
            } else if is_integer(a.dtype()) {
                contiguous(a)
            } else {
                return Err(Error::InvalidValue);
            };
            let mut shape = vec![1; n];
            shape[ax] = col.len();
            Ok(col
                .reshape(&shape)
                .ok_or(Error::InvalidValue)?
                .copy(Order::C))
        })
        .collect()
}

// Bits

/// `numpy.packbits(a, axis, bitorder)`: `uint8`s of 8 truth values each, along the axis or the
/// flattened array.
pub fn packbits(a: &DynArray, axis: Option<isize>, order: BitOrder) -> Result<DynArray> {
    if !is_integer(a.dtype()) && a.dtype() != DType::Bool {
        return Err(Error::InvalidValue);
    }
    let (src, ax) = match axis {
        None => (ravel(a, Order::C)?, 0),
        Some(ax) => (a.clone(), resolve_axis(ax, a.ndim())?),
    };
    let n = src.ndim();
    let mut shape = src.shape().to_vec();
    shape[ax] = shape[ax].div_ceil(8);
    let out = DynArray::zeros(DType::U8, &shape, Order::C)?;
    if out.is_empty() {
        return Ok(out);
    }
    let (ss, so) = (src.element_strides(), out.element_strides());
    with_real!(src.dtype(), T => {
        // SAFETY: `src` was checked when made and holds `T`s; `out` is new and of the packed shape.
        unsafe {
            packbits_raw::<T>(
                src.shape(),
                ax,
                (src.as_ptr().cast_const().cast(), &ss[..n]),
                (out.as_ptr(), &so[..n]),
                order,
            )
        }
    }, return Err(Error::InvalidValue));
    Ok(out)
}

/// `numpy.unpackbits(a, axis, count, bitorder)` of `uint8`s.
pub fn unpackbits(
    a: &DynArray,
    axis: Option<isize>,
    count: Option<isize>,
    order: BitOrder,
) -> Result<DynArray> {
    if a.dtype() != DType::U8 {
        return Err(Error::InvalidValue);
    }
    let (src, ax) = match axis {
        None => (ravel(a, Order::C)?, 0),
        Some(ax) => (a.clone(), resolve_axis(ax, a.ndim())?),
    };
    let n = src.ndim();
    let bits = src.shape()[ax].checked_mul(8).ok_or(Error::InvalidValue)?;
    let len = match count {
        None => bits,
        Some(c) if c >= 0 => c as usize,
        Some(c) => bits.saturating_sub(c.unsigned_abs()),
    };
    let mut shape = src.shape().to_vec();
    shape[ax] = len;
    let out = DynArray::zeros(DType::U8, &shape, Order::C)?;
    if out.is_empty() {
        return Ok(out);
    }
    let (ss, so) = (src.element_strides(), out.element_strides());
    // SAFETY: `src` was checked when made; `out` is new and of the unpacked shape.
    unsafe {
        unpackbits_raw(
            src.shape(),
            ax,
            (src.as_ptr().cast_const(), &ss[..n]),
            len,
            (out.as_ptr(), &so[..n]),
            order,
        )
    };
    Ok(out)
}

/// Whether every element of `a` is finite, as `numpy.asarray_chkfinite` checks; true for types
/// without NaN or infinities.
pub fn all_finite(a: &DynArray) -> bool {
    let es = a.element_strides();
    let n = a.ndim();
    let mut ok = true;
    macro_rules! scan {
        ($t:ty, $fin:expr) => {{
            let p = a.as_ptr().cast::<$t>();
            // SAFETY: `a` was checked when made; the offsets are its elements.
            each(a.shape(), [&es[..n]], |[o]| {
                ok &= $fin(unsafe { *p.offset(o) })
            });
        }};
    }
    match a.dtype() {
        DType::F32 => scan!(f32, f32::is_finite),
        DType::F64 => scan!(f64, f64::is_finite),
        DType::C64 => scan!(Complex<f32>, |c: Complex<f32>| c.re.is_finite()
            && c.im.is_finite()),
        DType::C128 => scan!(Complex<f64>, |c: Complex<f64>| c.re.is_finite()
            && c.im.is_finite()),
        _ => {}
    }
    ok
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f64s(a: &DynArray) -> Vec<f64> {
        a.to_vec::<f64>().unwrap()
    }

    fn arange(n: usize, shape: &[usize]) -> DynArray {
        DynArray::from_vec((0..n).map(|x| x as f64).collect::<Vec<_>>(), shape).unwrap()
    }

    #[test]
    fn copies_keep_the_layout_asked_for() {
        let a = arange(6, &[2, 3]);
        let f = copy(&a, Layout::F).unwrap();
        assert!(f.is_f_contiguous() && !f.is_c_contiguous());
        assert_eq!(f64s(&f), f64s(&a));
        let k = copy(&f, Layout::K).unwrap();
        assert!(k.is_f_contiguous());
        assert!(!shares(&k, &f));
        let t = copy(&a.t(), Layout::A).unwrap();
        assert!(t.is_f_contiguous());
        let c = astype(&a.t(), DType::I32, Layout::C, Casting::Unsafe).unwrap();
        assert!(c.is_c_contiguous());
        assert_eq!(c.to_vec::<i32>().unwrap(), vec![0, 3, 1, 4, 2, 5]);
        assert!(astype(&a, DType::I32, Layout::K, Casting::Safe).is_err());
    }

    #[test]
    fn casts_refuse_what_numpy_warns_about() {
        let nan = DynArray::from_vec(vec![1.0, f64::NAN], &[2]).unwrap();
        assert!(cast_checked(&nan, DType::I64).is_err());
        let big = DynArray::from_vec(vec![300.0f64], &[1]).unwrap();
        assert!(cast_checked(&big, DType::U8).is_err());
        assert!(cast_checked(&big, DType::I16).is_ok());
        assert!(scalar(Arg::Int(300), DType::U8).is_err());
        assert!(scalar(Arg::Float(f64::INFINITY), DType::I32).is_err());
        assert!(scalar(Arg::Float(1e300), DType::F32).is_err());
        let huge = DynArray::from_vec(vec![1e300f64], &[1]).unwrap();
        assert!(cast_checked(&huge, DType::F32).is_err());
        let s = scalar(Arg::Float(2.5), DType::C128).unwrap();
        assert_eq!(s.dtype(), DType::C128);
    }

    #[test]
    fn copyto_casts_broadcasts_and_masks() {
        let dst = DynArray::zeros(DType::F64, &[2, 3], Order::C).unwrap();
        let src = DynArray::from_vec(vec![1i32, 2, 3], &[3]).unwrap();
        let mask = DynArray::from_vec(
            vec![true, false, true]
                .into_iter()
                .map(RawBool::from)
                .collect::<Vec<_>>(),
            &[3],
        )
        .unwrap();
        copyto(&dst, Arg::Array(&src), Casting::SameKind, Some(&mask)).unwrap();
        assert_eq!(f64s(&dst), vec![1.0, 0.0, 3.0, 1.0, 0.0, 3.0]);
        assert!(
            copyto(
                &dst,
                Arg::Array(&cast_to(&dst, DType::C128).unwrap()),
                Casting::SameKind,
                None
            )
            .is_err()
        );
        fill(&dst, Arg::Int(7)).unwrap();
        assert_eq!(f64s(&dst), vec![7.0; 6]);
        let ro = broadcast_to(&src, &[2, 3]).unwrap();
        assert!(fill(&ro, Arg::Int(1)).is_err());
    }

    #[test]
    fn pad_insert_delete_resize() {
        let a = arange(3, &[3]);
        let p = pad(&a, &[(1, 2)], PadMode::Constant, Arg::Int(9)).unwrap();
        assert_eq!(f64s(&p), vec![9.0, 0.0, 1.0, 2.0, 9.0, 9.0]);
        let e = pad(&a, &[(1, 1)], PadMode::Edge, Arg::Int(0)).unwrap();
        assert_eq!(f64s(&e), vec![0.0, 0.0, 1.0, 2.0, 2.0]);
        let d = delete(&a, &[1], None).unwrap();
        assert_eq!(f64s(&d), vec![0.0, 2.0]);
        let v = DynArray::from_vec(vec![7.0, 8.0], &[2]).unwrap();
        let i = insert(&a, &[1, 3], false, &v, None).unwrap();
        assert_eq!(f64s(&i), vec![0.0, 7.0, 1.0, 2.0, 8.0]);
        let m = arange(4, &[2, 2]);
        let col = DynArray::from_vec(vec![5.0], &[]).unwrap();
        let j = insert(&m, &[1], true, &col, Some(1)).unwrap();
        assert_eq!(f64s(&j), vec![0.0, 5.0, 1.0, 2.0, 5.0, 3.0]);
        let r = resize(&a, &[2, 2]).unwrap();
        assert_eq!(f64s(&r), vec![0.0, 1.0, 2.0, 0.0]);
        let z = DynArray::from_vec(vec![0.0, 1.0, 2.0, 0.0], &[4]).unwrap();
        let t = trim_zeros(&z, &[0], true, true).unwrap();
        assert_eq!(f64s(&t), vec![1.0, 2.0]);
        assert!(shares(&t, &z));
    }

    #[test]
    fn selection() {
        let a = DynArray::from_vec(vec![0.0, 1.0, 0.0, 2.0], &[2, 2]).unwrap();
        let w = argwhere(&a).unwrap();
        assert_eq!(w.shape(), &[2, 2]);
        assert_eq!(w.to_vec::<i64>().unwrap(), vec![0, 1, 1, 1]);
        let cond =
            DynArray::from_vec(vec![RawBool::from(false), RawBool::from(true)], &[2]).unwrap();
        let c = compress(&cond, &a, Some(0)).unwrap();
        assert_eq!(f64s(&c), vec![0.0, 2.0]);
        let e = extract(&a, &a).unwrap();
        assert_eq!(f64s(&e), vec![1.0, 2.0]);
        let idx = DynArray::from_vec(vec![1i64, 0], &[2]).unwrap();
        let x = arange(2, &[2]);
        let y = DynArray::from_vec(vec![10i32, 20], &[2]).unwrap();
        let ch = choose(&idx, &[x.clone(), y], IndexMode::Raise).unwrap();
        assert_eq!(f64s(&ch), vec![10.0, 1.0]);
        let s = select(std::slice::from_ref(&cond), &[x], Arg::Int(-1)).unwrap();
        assert_eq!(f64s(&s), vec![-1.0, 1.0]);
    }

    #[test]
    fn writes() {
        let a = arange(4, &[4]);
        let mask = DynArray::from_vec([true, false, true, false].map(RawBool::from).to_vec(), &[4])
            .unwrap();
        let v = DynArray::from_vec(vec![8.0, 9.0], &[2]).unwrap();
        place(&a, &mask, Arg::Array(&v)).unwrap();
        assert_eq!(f64s(&a), vec![8.0, 1.0, 9.0, 3.0]);
        putmask(&a, &mask, Arg::Array(&v)).unwrap();
        assert_eq!(f64s(&a), vec![8.0, 1.0, 8.0, 3.0]);
        let ind = DynArray::from_vec(vec![-1i64, 1], &[2]).unwrap();
        put(&a, &ind, Arg::Int(5), IndexMode::Raise).unwrap();
        assert_eq!(f64s(&a), vec![8.0, 5.0, 8.0, 5.0]);
        let bad = DynArray::from_vec(vec![4i64], &[1]).unwrap();
        assert!(put(&a, &bad, Arg::Int(5), IndexMode::Raise).is_err());
        let m = arange(4, &[2, 2]);
        let ix = DynArray::from_vec(vec![1i64, 0], &[2, 1]).unwrap();
        let t = take_along_axis(&m, &ix, Some(1)).unwrap();
        assert_eq!(f64s(&t), vec![1.0, 2.0]);
        put_along_axis(&m, &ix, Arg::Int(-1), 1).unwrap();
        assert_eq!(f64s(&m), vec![0.0, -1.0, -1.0, 3.0]);
        let d = arange(9, &[3, 3]);
        fill_diagonal(&d, Arg::Int(0), false).unwrap();
        assert_eq!(f64s(&d), vec![0.0, 1.0, 2.0, 3.0, 0.0, 5.0, 6.0, 7.0, 0.0]);
    }

    #[test]
    fn index_arithmetic_and_bits() {
        let r = DynArray::from_vec(vec![1i64, 2], &[2]).unwrap();
        let c = DynArray::from_vec(vec![0i64, 3], &[2]).unwrap();
        let flat = ravel_multi_index(&[r, c], &[3, 4], IndexMode::Raise, false).unwrap();
        assert_eq!(flat.to_vec::<i64>().unwrap(), vec![4, 11]);
        let back = unravel_index(&flat, &[3, 4], false).unwrap();
        assert_eq!(back[1].to_vec::<i64>().unwrap(), vec![0, 3]);
        let ixs = ix(&[DynArray::from_vec(vec![0i64, 2], &[2]).unwrap()]).unwrap();
        assert_eq!(ixs[0].shape(), &[2]);
        let bits = DynArray::from_vec(vec![1u8, 0, 1], &[3]).unwrap();
        let p = packbits(&bits, None, BitOrder::Big).unwrap();
        assert_eq!(p.to_vec::<u8>().unwrap(), vec![0b1010_0000]);
        let u = unpackbits(&p, None, Some(3), BitOrder::Big).unwrap();
        assert_eq!(u.to_vec::<u8>().unwrap(), vec![1, 0, 1]);
        assert!(!all_finite(
            &DynArray::from_vec(vec![f64::NAN], &[1]).unwrap()
        ));
    }
}
