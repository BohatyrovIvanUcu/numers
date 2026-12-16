//! Shape manipulation, views, joining, splitting and rearranging on [`DynArray`].

use crate::DynArray;
use crate::dtype::DType;
use crate::dtype::promote_types;
use crate::error::{Error, Result};
use crate::kernels::complex::Complex;
use crate::kernels::element::{Cast, RawBool};
use crate::kernels::shape::{
    broadcast_shapes, copy_strided_c, copy_strided_f, copy_strided_to, repeat_raw, roll_raw,
    tile_raw,
};
use crate::kernels::walk::{axis_order, broadcast_strides, unary};
use crate::layout::{MAX_NDIM, checked_count as count};
use crate::layout::{Order, contiguous_strides};

/// Resolves an axis index (possibly negative) against `ndim`.
pub(crate) fn resolve_axis(axis: isize, ndim: usize) -> Result<usize> {
    let i = if axis < 0 { axis + ndim as isize } else { axis };
    usize::try_from(i)
        .ok()
        .filter(|&a| a < ndim)
        .ok_or(Error::AxisOutOfRange {
            axis: i as usize,
            ndim,
        })
}

/// Resolves a shape specification that may contain a single `-1` wildcard against `total` elements.
pub fn resolve_shape(raw: &[i64], total: usize) -> Result<Vec<usize>> {
    if raw.len() > MAX_NDIM {
        return Err(Error::TooManyDims(raw.len()));
    }
    let mut neg_idx = None;
    let mut known = 1usize;
    let mut out = vec![0usize; raw.len()];
    for (i, &d) in raw.iter().enumerate() {
        if d < 0 {
            if d != -1 || neg_idx.is_some() {
                return Err(Error::InvalidValue);
            }
            neg_idx = Some(i);
        } else {
            let du = d as usize;
            known = known.checked_mul(du).ok_or(Error::InvalidValue)?;
            out[i] = du;
        }
    }
    if let Some(idx) = neg_idx {
        if known == 0 || !total.is_multiple_of(known) {
            return Err(Error::LengthMismatch {
                data: total,
                shape: known,
            });
        }
        out[idx] = total / known;
    } else if known != total {
        return Err(Error::LengthMismatch {
            data: total,
            shape: known,
        });
    }
    Ok(out)
}

/// Returns `Some(Order::C)` or `Some(Order::F)` if `a`'s non-trivial axes follow C or F order,
/// or `None` for any mixed layout.
pub fn memory_order(a: &DynArray) -> Option<Order> {
    let shape = a.shape();
    let ndim = shape.len();
    if ndim <= 1 {
        return Some(Order::C);
    }
    let strides = a.element_strides();
    let order = axis_order(ndim, &[&strides[..ndim]]);
    let mut long = order[..ndim].iter().filter(|&&i| shape[i] != 1);
    if long.clone().is_sorted() {
        Some(Order::C)
    } else if long.by_ref().rev().is_sorted() {
        Some(Order::F)
    } else {
        None
    }
}

/// Attempts zero-copy stride computation for reshaping `old_shape`/`old_strides` into `new_shape`.
pub(crate) fn view_reshape_strides(
    old_shape: &[usize],
    old_strides: &[isize],
    elem_size: usize,
    new_shape: &[usize],
    order: Order,
) -> Option<[isize; MAX_NDIM]> {
    if new_shape.len() > MAX_NDIM {
        return None;
    }
    let total: usize = old_shape.iter().product();
    if total == 0 {
        return contiguous_strides(new_shape, elem_size, order)
            .ok()
            .map(|s| s.to_buf(0));
    }
    let f_order = order == Order::F;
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
        return contiguous_strides(new_shape, elem_size, order)
            .ok()
            .map(|s| s.to_buf(0));
    }
    let mut chunks = [(0usize, 0isize); MAX_NDIM];
    let mut n_chunks = 0usize;
    let mut push_chunk = |d: usize, st: isize| {
        if d == 1 {
            return;
        }
        if n_chunks > 0 && st == chunks[n_chunks - 1].1 * chunks[n_chunks - 1].0 as isize {
            chunks[n_chunks - 1].0 *= d;
        } else {
            chunks[n_chunks] = (d, st);
            n_chunks += 1;
        }
    };
    if f_order {
        for i in 0..old_shape.len() {
            push_chunk(old_shape[i], old_strides[i]);
        }
    } else {
        for i in (0..old_shape.len()).rev() {
            push_chunk(old_shape[i], old_strides[i]);
        }
    }

    let mut out = [0isize; MAX_NDIM];
    let mut chunk_idx = 0usize;
    let mut rem = if n_chunks > 0 { chunks[0].0 } else { 1 };
    let mut stride = if n_chunks > 0 {
        chunks[0].1
    } else {
        elem_size as isize
    };
    let step_axis = |i: usize,
                     chunk_idx: &mut usize,
                     rem: &mut usize,
                     stride: &mut isize,
                     out: &mut [isize; MAX_NDIM]|
     -> bool {
        let d = new_shape[i];
        if d == 1 {
            out[i] = *stride;
            return true;
        }
        if *rem == 1 {
            *chunk_idx += 1;
            if *chunk_idx >= n_chunks {
                return false;
            }
            *rem = chunks[*chunk_idx].0;
            *stride = chunks[*chunk_idx].1;
        }
        if !rem.is_multiple_of(d) {
            return false;
        }
        out[i] = *stride;
        *stride *= d as isize;
        *rem /= d;
        true
    };
    if f_order {
        for i in 0..new_shape.len() {
            if !step_axis(i, &mut chunk_idx, &mut rem, &mut stride, &mut out) {
                return None;
            }
        }
    } else {
        for i in (0..new_shape.len()).rev() {
            if !step_axis(i, &mut chunk_idx, &mut rem, &mut stride, &mut out) {
                return None;
            }
        }
    }
    Some(out)
}

/// Reshapes `a` to `shape` in `order`, returning a zero-copy view when possible unless
/// `copy == Some(true)`. Fails if `copy == Some(false)` and a copy would be needed.
pub fn reshape(
    a: &DynArray,
    shape: &[usize],
    order: Order,
    copy: Option<bool>,
) -> Result<DynArray> {
    if shape.len() > MAX_NDIM {
        return Err(Error::TooManyDims(shape.len()));
    }
    let need = count(shape).ok_or(Error::InvalidValue)?;
    if need != a.len() {
        return Err(Error::LengthMismatch {
            data: a.len(),
            shape: need,
        });
    }
    if copy != Some(true)
        && let Some(strides) =
            view_reshape_strides(a.shape(), a.strides(), a.dtype().size(), shape, order)
    {
        return a.view(0, shape, &strides[..shape.len()]);
    }
    if copy == Some(false) {
        return Err(Error::InvalidValue);
    }
    let out = DynArray::zeros(a.dtype(), shape, order)?;
    if !a.is_empty() {
        let es = a.dtype().size();
        let elem_strides = a.element_strides();
        // SAFETY: `a` and `out` have equal element counts, `out` is fresh contiguous memory.
        unsafe {
            match order {
                Order::C => copy_strided_c(
                    a.shape(),
                    a.as_ptr(),
                    &elem_strides[..a.ndim()],
                    out.as_ptr(),
                    es,
                ),
                Order::F => copy_strided_f(
                    a.shape(),
                    a.as_ptr(),
                    &elem_strides[..a.ndim()],
                    out.as_ptr(),
                    es,
                ),
            }
        }
    }
    Ok(out)
}

/// Flattens `a` to 1-D in `order`, returning a view when contiguous in `order` or copying otherwise.
pub fn ravel(a: &DynArray, order: Order) -> Result<DynArray> {
    let total = a.len();
    let es = a.dtype().size();
    let is_view = view_reshape_strides(a.shape(), a.strides(), es, &[total], order)
        .is_some_and(|s| total < 2 || s[0] == es as isize);
    reshape(a, &[total], order, (!is_view).then_some(true))
}

/// Flattens `a` to 1-D in `order`, always returning a fresh copy.
pub fn flatten(a: &DynArray, order: Order) -> Result<DynArray> {
    reshape(a, &[a.len()], order, Some(true))
}

/// Permutes axes of `a` (reversing them when `axes` is `None`). Always a zero-copy view.
pub fn transpose(a: &DynArray, axes: Option<&[usize]>) -> Result<DynArray> {
    match axes {
        None => Ok(a.t()),
        Some(ax) => a.permute(ax),
    }
}

/// Swaps the last two axes of `a`. Always a zero-copy view.
pub fn matrix_transpose(a: &DynArray) -> Result<DynArray> {
    let ndim = a.ndim();
    if ndim < 2 {
        return Err(Error::ShapeMismatch);
    }
    let mut axes: Vec<usize> = (0..ndim).collect();
    axes.swap(ndim - 2, ndim - 1);
    a.permute(&axes)
}

/// Swaps `axis1` and `axis2` without copying.
pub fn swapaxes(a: &DynArray, axis1: isize, axis2: isize) -> Result<DynArray> {
    let ndim = a.ndim();
    let ax1 = resolve_axis(axis1, ndim)?;
    let ax2 = resolve_axis(axis2, ndim)?;
    let mut axes: Vec<usize> = (0..ndim).collect();
    axes.swap(ax1, ax2);
    a.permute(&axes)
}

/// Moves axes in `source` to `destination` without copying.
pub fn moveaxis(a: &DynArray, source: &[isize], destination: &[isize]) -> Result<DynArray> {
    let ndim = a.ndim();
    if source.len() != destination.len() {
        return Err(Error::ShapeMismatch);
    }
    let mut seen_s = [false; MAX_NDIM];
    let mut seen_d = [false; MAX_NDIM];
    let mut src = [0usize; MAX_NDIM];
    let mut dst = [0usize; MAX_NDIM];
    for i in 0..source.len() {
        let s = resolve_axis(source[i], ndim)?;
        let d = resolve_axis(destination[i], ndim)?;
        if std::mem::replace(&mut seen_s[s], true) || std::mem::replace(&mut seen_d[d], true) {
            return Err(Error::NotAPermutation);
        }
        src[i] = s;
        dst[i] = d;
    }
    let mut axes = [0usize; MAX_NDIM];
    for i in 0..source.len() {
        axes[dst[i]] = src[i];
    }
    let mut rem = (0..ndim).filter(|i| !seen_s[*i]);
    for (i, slot) in axes[..ndim].iter_mut().enumerate() {
        if !seen_d[i] {
            *slot = rem.next().expect("remaining axes match");
        }
    }
    a.permute(&axes[..ndim])
}

/// Rolls `axis` backwards until it lies before `start`, without copying.
pub fn rollaxis(a: &DynArray, axis: isize, start: isize) -> Result<DynArray> {
    let ndim = a.ndim();
    let ax = resolve_axis(axis, ndim)?;
    let start = if start < 0 {
        start + ndim as isize
    } else {
        start
    };
    let start = usize::try_from(start).map_err(|_| Error::InvalidValue)?;
    if start > ndim {
        return Err(Error::AxisOutOfRange { axis: start, ndim });
    }
    if ax == start || ax + 1 == start {
        return Ok(a.clone());
    }
    let mut axes: Vec<usize> = (0..ndim).collect();
    axes.remove(ax);
    let ins = if start > ax { start - 1 } else { start };
    axes.insert(ins, ax);
    a.permute(&axes)
}

/// Removes axes of length 1 without copying.
pub fn squeeze(a: &DynArray, axes: Option<&[isize]>) -> Result<DynArray> {
    let shape = a.shape();
    let strides = a.strides();
    let ndim = shape.len();
    let mut drop = [false; MAX_NDIM];
    match axes {
        None => {
            for (i, &d) in shape.iter().enumerate() {
                drop[i] = d == 1;
            }
        }
        Some(ax_list) => {
            for &raw_ax in ax_list {
                let ax = resolve_axis(raw_ax, ndim)?;
                if shape[ax] != 1 || std::mem::replace(&mut drop[ax], true) {
                    return Err(Error::InvalidValue);
                }
            }
        }
    }
    let mut ns = [0usize; MAX_NDIM];
    let mut nst = [0isize; MAX_NDIM];
    let mut n = 0usize;
    for i in 0..ndim {
        if !drop[i] {
            ns[n] = shape[i];
            nst[n] = strides[i];
            n += 1;
        }
    }
    a.view(0, &ns[..n], &nst[..n])
}

/// Inserts axes of length 1 at `axes` without copying.
pub fn expand_dims(a: &DynArray, axes: &[isize]) -> Result<DynArray> {
    let shape = a.shape();
    let strides = a.strides();
    let out_ndim = shape.len() + axes.len();
    if out_ndim > MAX_NDIM {
        return Err(Error::TooManyDims(out_ndim));
    }
    let mut inserted = [false; MAX_NDIM];
    for &ax in axes {
        let pos = resolve_axis(ax, out_ndim)?;
        if std::mem::replace(&mut inserted[pos], true) {
            return Err(Error::InvalidValue);
        }
    }
    let mut ns = [0usize; MAX_NDIM];
    let mut nst = [0isize; MAX_NDIM];
    let mut j = 0usize;
    for i in 0..out_ndim {
        if inserted[i] {
            ns[i] = 1;
            nst[i] = 0;
        } else {
            ns[i] = shape[j];
            nst[i] = strides[j];
            j += 1;
        }
    }
    a.view(0, &ns[..out_ndim], &nst[..out_ndim])
}

/// Promotes `a` to at least `target_nd` (1, 2, or 3) dimensions without copying.
pub fn atleast_nd(a: &DynArray, target_nd: usize) -> Result<DynArray> {
    let shape = a.shape();
    let strides = a.strides();
    let (ns, nst): (&[usize], &[isize]) = match (target_nd, shape.len()) {
        (1, 0) => (&[1], &[0]),
        (2, 0) => (&[1, 1], &[0, 0]),
        (2, 1) => (&[1, shape[0]], &[0, strides[0]]),
        (3, 0) => (&[1, 1, 1], &[0, 0, 0]),
        (3, 1) => (&[1, shape[0], 1], &[0, strides[0], 0]),
        (3, 2) => (&[shape[0], shape[1], 1], &[strides[0], strides[1], 0]),
        _ => return Ok(a.clone()),
    };
    a.view(0, ns, nst)
}

/// Broadcasts `a` to `shape` as a read-only zero-copy view.
pub fn broadcast_to(a: &DynArray, shape: &[usize]) -> Result<DynArray> {
    if shape.len() > MAX_NDIM {
        return Err(Error::TooManyDims(shape.len()));
    }
    if count(shape).is_none() {
        return Err(Error::InvalidValue);
    }
    let st = broadcast_strides(a.shape(), a.strides(), shape)?;
    let mut view = a.view(0, shape, &st[..shape.len()])?;
    view.set_read_only();
    Ok(view)
}

/// Broadcasts `arrays` to a common shape as read-only zero-copy views.
pub fn broadcast_arrays(arrays: &[&DynArray]) -> Result<Vec<DynArray>> {
    if arrays.is_empty() {
        return Err(Error::Empty);
    }
    let shapes: Vec<&[usize]> = arrays.iter().map(|a| a.shape()).collect();
    let target = broadcast_shapes(&shapes)?;
    arrays.iter().map(|a| broadcast_to(a, &target)).collect()
}

/// Mode for [`join`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JoinMode {
    Concatenate(Option<isize>),
    Stack(isize),
    Vstack,
    Hstack,
    Dstack,
    ColumnStack,
}

/// Casts `a` to `dtype`, supporting real types as well as promotion into `C64`/`C128`.
pub(crate) fn cast_to(a: &DynArray, dtype: DType) -> Result<DynArray> {
    if a.dtype() == dtype {
        return Ok(a.clone());
    }
    if !matches!(a.dtype(), DType::C64 | DType::C128) && !matches!(dtype, DType::C64 | DType::C128)
    {
        return a.astype(dtype);
    }
    let out = DynArray::zeros(dtype, a.shape(), Order::C)?;
    let n = a.ndim();
    let (ss, sd) = (a.element_strides(), out.element_strides());
    macro_rules! to_c64 {
        ($($d:ident $t:ty),*) => {
            match a.dtype() {
                $(DType::$d => unsafe {
                    unary::<$t, Complex<f32>>(
                        a.shape(),
                        (a.as_ptr().cast(), &ss[..n]),
                        (out.as_ptr().cast(), &sd[..n]),
                        |x| Complex::new(Cast::<f64>::cast(x) as f32, 0.0),
                    );
                },)*
                DType::C64 => unreachable!(),
                DType::C128 => unsafe {
                    unary::<Complex<f64>, Complex<f32>>(
                        a.shape(),
                        (a.as_ptr().cast(), &ss[..n]),
                        (out.as_ptr().cast(), &sd[..n]),
                        |c| Complex::new(c.re as f32, c.im as f32),
                    );
                },
                DType::Opaque { .. } => return Err(Error::InvalidValue),
            }
        };
    }
    macro_rules! to_c128 {
        ($($d:ident $t:ty),*) => {
            match a.dtype() {
                $(DType::$d => unsafe {
                    unary::<$t, Complex<f64>>(
                        a.shape(),
                        (a.as_ptr().cast(), &ss[..n]),
                        (out.as_ptr().cast(), &sd[..n]),
                        |x| Complex::new(Cast::<f64>::cast(x), 0.0),
                    );
                },)*
                DType::C64 => unsafe {
                    unary::<Complex<f32>, Complex<f64>>(
                        a.shape(),
                        (a.as_ptr().cast(), &ss[..n]),
                        (out.as_ptr().cast(), &sd[..n]),
                        |c| Complex::new(c.re as f64, c.im as f64),
                    );
                },
                DType::C128 => unreachable!(),
                DType::Opaque { .. } => return Err(Error::InvalidValue),
            }
        };
    }
    match dtype {
        DType::C64 => to_c64!(
            Bool RawBool, I8 i8, U8 u8, I16 i16, U16 u16, I32 i32, U32 u32, I64 i64, U64 u64,
            F32 f32, F64 f64
        ),
        DType::C128 => to_c128!(
            Bool RawBool, I8 i8, U8 u8, I16 i16, U16 u16, I32 i32, U32 u32, I64 i64, U64 u64,
            F32 f32, F64 f64
        ),
        _ => return Err(Error::InvalidValue),
    }
    Ok(out)
}

/// Joins `arrays` according to `mode`, promoting dtypes when needed.
pub fn join(arrays: &[&DynArray], mode: JoinMode) -> Result<DynArray> {
    if arrays.is_empty() {
        return Err(Error::Empty);
    }
    let mut common = arrays[0].dtype();
    for a in &arrays[1..] {
        if a.dtype() != common {
            common = promote_types(common, a.dtype())?;
        }
    }
    let mut shaped: Vec<DynArray> = Vec::with_capacity(arrays.len());
    for &a in arrays {
        let a = match mode {
            JoinMode::Concatenate(None) => ravel(a, Order::C)?,
            JoinMode::Concatenate(Some(_)) => {
                if a.ndim() == 0 {
                    return Err(Error::InvalidValue);
                }
                a.clone()
            }
            JoinMode::Stack(_) => a.clone(),
            JoinMode::Vstack => atleast_nd(a, 2)?,
            JoinMode::Hstack => a.clone(),
            JoinMode::Dstack => atleast_nd(a, 3)?,
            JoinMode::ColumnStack => match a.ndim() {
                0 => a.view(0, &[1, 1], &[0, 0])?,
                1 => a.view(0, &[a.shape()[0], 1], &[a.strides()[0], 0])?,
                _ => a.clone(),
            },
        };
        shaped.push(cast_to(&a, common)?);
    }

    let axis: usize;
    let mut out_shape: Vec<usize>;
    match mode {
        JoinMode::Stack(raw_ax) => {
            let out_ndim = shaped[0].ndim() + 1;
            if out_ndim > MAX_NDIM {
                return Err(Error::TooManyDims(out_ndim));
            }
            axis = resolve_axis(raw_ax, out_ndim)?;
            let base = shaped[0].shape().to_vec();
            if shaped.iter().any(|a| a.shape() != base.as_slice()) {
                return Err(Error::ShapeMismatch);
            }
            for a in &mut shaped {
                *a = expand_dims(a, &[axis as isize])?;
            }
            out_shape = shaped[0].shape().to_vec();
            out_shape[axis] = shaped.len();
        }
        JoinMode::Hstack => {
            let ndim = shaped[0].ndim();
            if ndim == 0 {
                axis = 0;
                if shaped.iter().any(|a| a.ndim() != 0) {
                    return Err(Error::ShapeMismatch);
                }
                for a in &mut shaped {
                    *a = a.view(0, &[1], &[0])?;
                }
                out_shape = vec![shaped.len()];
            } else {
                axis = usize::from(ndim > 1);
                out_shape = shaped[0].shape().to_vec();
                out_shape[axis] = 0;
                for a in &shaped {
                    if a.ndim() != ndim
                        || (0..ndim).any(|i| i != axis && a.shape()[i] != out_shape[i])
                    {
                        return Err(Error::ShapeMismatch);
                    }
                    out_shape[axis] += a.shape()[axis];
                }
            }
        }
        JoinMode::Concatenate(ax_opt) => {
            let ndim = shaped[0].ndim();
            axis = match ax_opt {
                None => 0,
                Some(ax) => resolve_axis(ax, ndim)?,
            };
            out_shape = shaped[0].shape().to_vec();
            out_shape[axis] = 0;
            for a in &shaped {
                if a.ndim() != ndim || (0..ndim).any(|i| i != axis && a.shape()[i] != out_shape[i])
                {
                    return Err(Error::ShapeMismatch);
                }
                out_shape[axis] += a.shape()[axis];
            }
        }
        JoinMode::Vstack | JoinMode::Dstack | JoinMode::ColumnStack => {
            axis = match mode {
                JoinMode::Dstack => 2,
                JoinMode::ColumnStack => 1,
                _ => 0,
            };
            let ndim = shaped[0].ndim();
            out_shape = shaped[0].shape().to_vec();
            out_shape[axis] = 0;
            for a in &shaped {
                if a.ndim() != ndim || (0..ndim).any(|i| i != axis && a.shape()[i] != out_shape[i])
                {
                    return Err(Error::ShapeMismatch);
                }
                out_shape[axis] += a.shape()[axis];
            }
        }
    }

    let out = DynArray::zeros(common, &out_shape, Order::C)?;
    if !out_shape.contains(&0) {
        let es = common.size();
        let ndim = out_shape.len();
        let dst_strides = out.element_strides();
        let dst_ptr = out.as_ptr();
        let mut offset = 0isize;
        for a in &shaped {
            let s = a.shape();
            let src_strides = a.element_strides();
            // SAFETY: `offset` advances by `s[axis]`, so every slice writes disjoint regions of `out`.
            unsafe {
                let dp = dst_ptr.offset(offset * dst_strides[axis] * es as isize);
                copy_strided_to(
                    s,
                    (a.as_ptr().cast_const(), &src_strides[..ndim]),
                    (dp, &dst_strides[..ndim]),
                    es,
                );
            }
            offset += s[axis] as isize;
        }
    }
    Ok(out)
}

/// Splits `a` into `sections` views along `axis`. If `equal_only` is true, `shape[axis]` must
/// be divisible by `sections`.
pub fn split_sections(
    a: &DynArray,
    sections: usize,
    axis: isize,
    equal_only: bool,
) -> Result<Vec<DynArray>> {
    if sections == 0 {
        return Err(Error::InvalidValue);
    }
    let ax = resolve_axis(axis, a.ndim())?;
    let len = a.shape()[ax];
    if equal_only && !len.is_multiple_of(sections) {
        return Err(Error::ShapeMismatch);
    }
    let base_sz = len / sections;
    let rem = len % sections;
    let mut out = Vec::with_capacity(sections);
    let mut prev = 0usize;
    for i in 0..sections {
        let count = base_sz + usize::from(i < rem);
        out.push(a.slice(ax, prev, 1, count)?);
        prev += count;
    }
    Ok(out)
}

/// Splits `a` at explicit `indices` along `axis` into zero-copy views.
pub fn split_indices(a: &DynArray, indices: &[isize], axis: isize) -> Result<Vec<DynArray>> {
    let ax = resolve_axis(axis, a.ndim())?;
    let len = a.shape()[ax];
    let mut out = Vec::with_capacity(indices.len() + 1);
    let mut prev = 0usize;
    for &idx in indices {
        let cur = if idx < 0 {
            (idx + len as isize).max(0) as usize
        } else {
            (idx as usize).min(len)
        };
        let count = cur.saturating_sub(prev);
        out.push(a.slice(ax, prev.min(len), 1, count)?);
        prev = cur;
    }
    let count = len.saturating_sub(prev);
    out.push(a.slice(ax, prev.min(len), 1, count)?);
    Ok(out)
}

/// Unstacks `a` along `axis` into zero-copy views with `axis` removed.
pub fn unstack(a: &DynArray, axis: isize) -> Result<Vec<DynArray>> {
    if a.ndim() == 0 {
        return Err(Error::InvalidValue);
    }
    let ax = resolve_axis(axis, a.ndim())?;
    let shape = a.shape();
    let strides = a.strides();
    let len = shape[ax];
    let mut ns = shape.to_vec();
    ns.remove(ax);
    let st_ax = strides[ax];
    let mut nst = strides.to_vec();
    nst.remove(ax);
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        let delta = if ns.contains(&0) {
            0
        } else {
            i as isize * st_ax
        };
        out.push(a.view(delta, &ns, &nst)?);
    }
    Ok(out)
}

/// Reverses elements along `axes` (all axes when `None`) without copying.
pub fn flip(a: &DynArray, axes: Option<&[isize]>) -> Result<DynArray> {
    let ndim = a.ndim();
    let ax_list: Vec<usize> = match axes {
        None => (0..ndim).collect(),
        Some(raw) => {
            let mut seen = [false; MAX_NDIM];
            let mut v = Vec::with_capacity(raw.len());
            for &ax in raw {
                let pos = resolve_axis(ax, ndim)?;
                if std::mem::replace(&mut seen[pos], true) {
                    return Err(Error::InvalidValue);
                }
                v.push(pos);
            }
            v
        }
    };
    let shape = a.shape();
    let mut strides = a.strides().to_vec();
    let mut delta = 0isize;
    let empty = a.is_empty();
    for &ax in &ax_list {
        if !empty && shape[ax] > 1 {
            delta += (shape[ax] as isize - 1) * strides[ax];
        }
        strides[ax] = -strides[ax];
    }
    a.view(delta, shape, &strides)
}

/// Rotates `a` by `k * 90` degrees in the `(axes.0, axes.1)` plane without copying.
pub fn rot90(a: &DynArray, k: isize, axes: (isize, isize)) -> Result<DynArray> {
    let ndim = a.ndim();
    if ndim < 2 {
        return Err(Error::ShapeMismatch);
    }
    let a0 = resolve_axis(axes.0, ndim)?;
    let a1 = resolve_axis(axes.1, ndim)?;
    if a0 == a1 {
        return Err(Error::NotAPermutation);
    }
    let mut shape = a.shape().to_vec();
    let mut strides = a.strides().to_vec();
    let mut delta = 0isize;
    let empty = a.is_empty();
    let mut flip_one = |ax: usize, st: &mut [isize]| {
        if !empty && shape[ax] > 1 {
            delta += (shape[ax] as isize - 1) * st[ax];
        }
        st[ax] = -st[ax];
    };
    match k.rem_euclid(4) {
        0 => {}
        1 => {
            flip_one(a1, &mut strides);
            shape.swap(a0, a1);
            strides.swap(a0, a1);
        }
        2 => {
            flip_one(a0, &mut strides);
            flip_one(a1, &mut strides);
        }
        _ => {
            flip_one(a0, &mut strides);
            shape.swap(a0, a1);
            strides.swap(a0, a1);
        }
    }
    a.view(delta, &shape, &strides)
}

/// Shifts elements along `axis` (or the flattened array when `None`) by `shift`.
pub fn roll(a: &DynArray, shift: isize, axis: Option<isize>) -> Result<DynArray> {
    let es = a.dtype().size();
    match axis {
        None => {
            let flat = ravel(a, Order::C)?;
            let n = flat.len();
            let out = DynArray::zeros(a.dtype(), a.shape(), Order::C)?;
            if n > 0 {
                let sa = [flat.element_strides()[0]];
                let sd = [1isize];
                // SAFETY: `flat` has `n` elements and `out` is contiguous for `n` elements.
                unsafe {
                    roll_raw(
                        &[n],
                        0,
                        shift,
                        (flat.as_ptr().cast_const(), &sa),
                        (out.as_ptr(), &sd),
                        es,
                    );
                }
            }
            Ok(out)
        }
        Some(ax) => {
            let ax = resolve_axis(ax, a.ndim())?;
            let shape = a.shape();
            let out = DynArray::zeros(a.dtype(), shape, Order::C)?;
            if !a.is_empty() {
                let sa = a.element_strides();
                let sd = out.element_strides();
                // SAFETY: `a` and `out` have the same `shape`.
                unsafe {
                    roll_raw(
                        shape,
                        ax,
                        shift,
                        (a.as_ptr().cast_const(), &sa[..a.ndim()]),
                        (out.as_ptr(), &sd[..a.ndim()]),
                        es,
                    );
                }
            }
            Ok(out)
        }
    }
}

/// Repeats elements along `axis` (or the flattened array when `None`) according to `repeats`.
pub fn repeat(a: &DynArray, repeats: &[usize], axis: Option<isize>) -> Result<DynArray> {
    let (src, ax) = match axis {
        None => (ravel(a, Order::C)?, 0usize),
        Some(ax) => (a.clone(), resolve_axis(ax, a.ndim())?),
    };
    let shape = src.shape();
    if repeats.len() != 1 && repeats.len() != shape[ax] {
        return Err(Error::ShapeMismatch);
    }
    let new_len = if repeats.len() == 1 {
        shape[ax]
            .checked_mul(repeats[0])
            .ok_or(Error::InvalidValue)?
    } else {
        repeats.iter().sum()
    };
    let mut out_shape = shape.to_vec();
    out_shape[ax] = new_len;
    let out = DynArray::zeros(src.dtype(), &out_shape, Order::C)?;
    if !out.is_empty() {
        let es = src.dtype().size();
        let sa = src.element_strides();
        let sd = out.element_strides();
        // SAFETY: `src` and `out` match `shape` and `out_shape`.
        unsafe {
            repeat_raw(
                shape,
                ax,
                repeats,
                (src.as_ptr().cast_const(), &sa[..src.ndim()]),
                (out.as_ptr(), &sd[..out.ndim()]),
                es,
            );
        }
    }
    Ok(out)
}

/// Tiles `a` according to `reps`.
pub fn tile(a: &DynArray, reps: &[usize]) -> Result<DynArray> {
    let ndim = a.ndim().max(reps.len());
    if ndim > MAX_NDIM {
        return Err(Error::TooManyDims(ndim));
    }
    if ndim == 0 {
        return Ok(a.copy(Order::C));
    }
    let mut out_shape = vec![1usize; ndim];
    let a_lead = ndim - a.ndim();
    let r_lead = ndim - reps.len();
    for (i, &d) in a.shape().iter().enumerate() {
        out_shape[a_lead + i] *= d;
    }
    for (i, &r) in reps.iter().enumerate() {
        out_shape[r_lead + i] = out_shape[r_lead + i]
            .checked_mul(r)
            .ok_or(Error::InvalidValue)?;
    }
    let out = DynArray::zeros(a.dtype(), &out_shape, Order::C)?;
    if !out.is_empty() {
        let es = a.dtype().size();
        let sa = a.element_strides();
        let sd = out.element_strides();
        // SAFETY: `a` and `out` match `a.shape()` and `out_shape`.
        unsafe {
            tile_raw(
                a.shape(),
                (a.as_ptr().cast_const(), &sa[..a.ndim()]),
                &out_shape,
                (out.as_ptr(), &sd[..ndim]),
                es,
            );
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dtype::Item;
    use std::sync::Arc;

    fn arr<T: Item>(v: Vec<T>, shape: &[usize]) -> DynArray {
        DynArray::from_vec(v, shape).unwrap()
    }

    #[test]
    fn views_share_storage() {
        let a = arr((0..12i64).collect(), &[3, 4]);
        let r = reshape(&a, &[2, 6], Order::C, None).unwrap();
        assert!(Arc::ptr_eq(r.storage(), a.storage()));
        assert_eq!(r.shape(), &[2, 6]);

        let rav = ravel(&a, Order::C).unwrap();
        assert!(Arc::ptr_eq(rav.storage(), a.storage()));
        assert_eq!(rav.shape(), &[12]);

        let fl = flatten(&a, Order::C).unwrap();
        assert!(!Arc::ptr_eq(fl.storage(), a.storage()));
        assert_eq!(fl.to_vec::<i64>().unwrap(), (0..12).collect::<Vec<_>>());

        let t = transpose(&a, None).unwrap();
        assert!(Arc::ptr_eq(t.storage(), a.storage()));
        assert_eq!(t.shape(), &[4, 3]);
        assert!(ravel(&t, Order::C).unwrap().len() == 12);
        assert!(!Arc::ptr_eq(
            ravel(&t, Order::C).unwrap().storage(),
            a.storage()
        ));
        assert!(reshape(&t, &[12], Order::C, Some(false)).is_err());

        let sw = swapaxes(&a, 0, 1).unwrap();
        assert!(Arc::ptr_eq(sw.storage(), a.storage()));
        let mv = moveaxis(&arr(vec![1i32; 24], &[2, 3, 4]), &[0, 2], &[2, 0]).unwrap();
        assert_eq!(mv.shape(), &[4, 3, 2]);
        let rl = rollaxis(&arr(vec![1i32; 24], &[2, 3, 4]), 2, 0).unwrap();
        assert_eq!(rl.shape(), &[4, 2, 3]);

        let exp = expand_dims(&a, &[0, -1]).unwrap();
        assert!(Arc::ptr_eq(exp.storage(), a.storage()));
        assert_eq!(exp.shape(), &[1, 3, 4, 1]);
        let sq = squeeze(&exp, None).unwrap();
        assert!(Arc::ptr_eq(sq.storage(), a.storage()));
        assert_eq!(sq.shape(), &[3, 4]);

        let flp = flip(&a, Some(&[1])).unwrap();
        assert!(Arc::ptr_eq(flp.storage(), a.storage()));
        assert_eq!(
            flp.to_vec::<i64>().unwrap(),
            [3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8]
        );

        let rot = rot90(&a, 1, (0, 1)).unwrap();
        assert!(Arc::ptr_eq(rot.storage(), a.storage()));
        assert_eq!(rot.shape(), &[4, 3]);
    }

    #[test]
    fn broadcast_and_split_views() {
        let v = arr(vec![1i32, 2, 3], &[3]);
        let b = broadcast_to(&v, &[2, 3]).unwrap();
        assert!(Arc::ptr_eq(b.storage(), v.storage()));
        assert!(!b.is_writeable());
        assert_eq!(b.to_vec::<i32>().unwrap(), [1, 2, 3, 1, 2, 3]);

        let col = arr(vec![10i32, 20], &[2, 1]);
        let ba = broadcast_arrays(&[&v, &col]).unwrap();
        assert!(Arc::ptr_eq(ba[0].storage(), v.storage()));
        assert!(Arc::ptr_eq(ba[1].storage(), col.storage()));
        assert!(!ba[0].is_writeable() && !ba[1].is_writeable());

        let m = arr((0..12i32).collect(), &[3, 4]);
        let parts = split_sections(&m, 2, 1, true).unwrap();
        assert_eq!(parts.len(), 2);
        assert!(Arc::ptr_eq(parts[0].storage(), m.storage()));
        assert!(Arc::ptr_eq(parts[1].storage(), m.storage()));
        assert_eq!(parts[0].to_vec::<i32>().unwrap(), [0, 1, 4, 5, 8, 9]);
        assert_eq!(parts[1].to_vec::<i32>().unwrap(), [2, 3, 6, 7, 10, 11]);

        let un = unstack(&m, 0).unwrap();
        assert_eq!(un.len(), 3);
        assert!(Arc::ptr_eq(un[0].storage(), m.storage()));
        assert_eq!(un[2].to_vec::<i32>().unwrap(), [8, 9, 10, 11]);
    }

    #[test]
    fn join_roll_repeat_tile_and_opaque() {
        let a = arr(vec![1i32, 2], &[2]);
        let b = arr(vec![3.0f64, 4.0], &[2]);
        let cat = join(&[&a, &b], JoinMode::Concatenate(Some(0))).unwrap();
        assert_eq!(cat.dtype(), DType::F64);
        assert_eq!(cat.to_vec::<f64>().unwrap(), [1.0, 2.0, 3.0, 4.0]);

        let st = join(&[&a, &a], JoinMode::Stack(1)).unwrap();
        assert_eq!(st.shape(), &[2, 2]);
        assert_eq!(st.to_vec::<i32>().unwrap(), [1, 1, 2, 2]);

        assert_eq!(
            roll(&arr(vec![1, 2, 3, 4], &[4]), 1, Some(0))
                .unwrap()
                .to_vec::<i32>()
                .unwrap(),
            [4, 1, 2, 3]
        );
        assert_eq!(
            repeat(&arr(vec![1, 2], &[2]), &[2, 3], Some(0))
                .unwrap()
                .to_vec::<i32>()
                .unwrap(),
            [1, 1, 2, 2, 2]
        );
        assert_eq!(
            tile(&arr(vec![1, 2], &[2]), &[2, 2])
                .unwrap()
                .to_vec::<i32>()
                .unwrap(),
            [1, 2, 1, 2, 1, 2, 1, 2]
        );

        let d = DType::opaque(8, 8).unwrap();
        let op1 = DynArray::zeros(d, &[2, 3], Order::C).unwrap();
        let op_t = transpose(&op1, None).unwrap();
        assert!(Arc::ptr_eq(op_t.storage(), op1.storage()));
        assert_eq!(op_t.shape(), &[3, 2]);
        let op_cat = join(&[&op1, &op1], JoinMode::Concatenate(Some(0))).unwrap();
        assert_eq!(op_cat.shape(), &[4, 3]);
    }
}
