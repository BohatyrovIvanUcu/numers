//! Array manipulation kernels: padding, resizing, trimming, diagonals, indexing along an axis,
//! index raveling/unraveling, and bit packing.

use crate::MAX_NDIM;
use crate::kernels::element::Element;
use crate::kernels::shape::copy_strided_c;
use crate::kernels::walk::lines;

/// Boundary mode for [`pad_raw`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PadMode {
    Constant,
    Edge,
    Reflect,
    Symmetric,
    Wrap,
}

/// Bounds-handling mode for index conversion (`ravel_multi_index`, `put`, `choose`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IndexMode {
    Raise,
    Wrap,
    Clip,
}

/// Bit ordering inside packed bytes for [`packbits_raw`] and [`unpackbits_raw`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BitOrder {
    Big,
    Little,
}

/// Error returned when an index coordinate is out of bounds under [`IndexMode::Raise`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IndexError;

/// Maps an output coordinate `i` along an axis padded with `before` elements from `0..len`.
///
/// Returns `None` for padded positions in [`PadMode::Constant`] or when mirroring an empty axis.
pub fn pad_coord(i: usize, before: usize, len: usize, mode: PadMode) -> Option<usize> {
    if i >= before && i - before < len {
        return Some(i - before);
    }
    if len == 0 {
        return None;
    }
    let rel = i as isize - before as isize;
    match mode {
        PadMode::Constant => None,
        PadMode::Edge => Some(if rel < 0 { 0 } else { len - 1 }),
        PadMode::Reflect => {
            if len == 1 {
                Some(0)
            } else {
                let period = (2 * (len - 1)) as isize;
                let d = rel.rem_euclid(period) as usize;
                Some(if d < len { d } else { 2 * (len - 1) - d })
            }
        }
        PadMode::Symmetric => {
            let period = (2 * len) as isize;
            let d = rel.rem_euclid(period) as usize;
            Some(if d < len { d } else { 2 * len - 1 - d })
        }
        PadMode::Wrap => Some(rel.rem_euclid(len as isize) as usize),
    }
}

/// Pads an N-D array into a preallocated C-contiguous `out` buffer of `out_shape`.
///
/// For [`PadMode::Constant`], `constants[ax]` gives `(before_val, after_val)` byte slices of length
/// `elem_size`.
///
/// # Safety
/// - `src` and `out` must be non-overlapping and valid for reads/writes of all strided / output
///   elements of size `elem_size`.
/// - `src_shape.len() == out_shape.len() <= MAX_NDIM`, `pad_widths.len() == src_shape.len()`, and
///   `out_shape[ax] == pad_widths[ax].0 + src_shape[ax] + pad_widths[ax].1`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn pad_raw(
    src_shape: &[usize],
    src: *const u8,
    src_elem_strides: &[isize],
    pad_widths: &[(usize, usize)],
    out_shape: &[usize],
    out: *mut u8,
    mode: PadMode,
    constants: &[(*const u8, *const u8)],
    elem_size: usize,
) {
    let ndim = src_shape.len();
    if elem_size == 0 || out_shape.contains(&0) {
        return;
    }
    if ndim == 0 {
        unsafe { out.copy_from_nonoverlapping(src, elem_size) };
        return;
    }
    let mut out_strides = [1usize; MAX_NDIM];
    for ax in (0..ndim - 1).rev() {
        out_strides[ax] = out_strides[ax + 1] * out_shape[ax + 1];
    }

    // 1. Copy the inner block directly to `[before_0.., ..., before_{k-1}..]` in `out`.
    if !src_shape.contains(&0) {
        let mut center_offset = 0usize;
        for (ax, &(before, _)) in pad_widths.iter().enumerate() {
            center_offset += before * out_strides[ax];
        }
        let dst_center = unsafe { out.add(center_offset * elem_size) };
        let dst_elem_strides: Vec<isize> =
            out_strides[..ndim].iter().map(|&s| s as isize).collect();
        let src_is_c =
            (0..ndim).all(|i| src_shape[i] == 1 || src_elem_strides[i] == out_strides[i] as isize);
        if src_is_c && src_shape == out_shape {
            unsafe {
                copy_strided_c(src_shape, src, src_elem_strides, dst_center, elem_size);
            }
        } else {
            unsafe {
                crate::kernels::shape::copy_strided_to(
                    src_shape,
                    (src, src_elem_strides),
                    (dst_center, &dst_elem_strides),
                    elem_size,
                );
            }
        }
    }

    // 2. Pad axes from outermost to innermost (`0..ndim`) to match NumPy's corner overwrite order.
    let mut prefix_shape = [1usize; MAX_NDIM];
    let mut prefix_strides = [0isize; MAX_NDIM];
    for ax in 0..ndim {
        let (before, after) = pad_widths[ax];
        if before == 0 && after == 0 {
            continue;
        }
        let len = src_shape[ax];
        let o_len = out_shape[ax];
        let slab_bytes = out_strides[ax] * elem_size;
        let axis_byte_step = out_strides[ax] * elem_size;

        // Outer axes `< ax` have already been padded across `0..out_shape[j]`.
        for j in 0..ax {
            prefix_shape[j] = out_shape[j];
            prefix_strides[j] = out_strides[j] as isize;
        }

        let fill_outer = |dst_start: usize, dst_end: usize, is_before: bool| {
            let fill_val = if is_before {
                constants[ax].0
            } else {
                constants[ax].1
            };
            let run_slab = |base_ptr: *mut u8| unsafe {
                for dst_i in dst_start..dst_end {
                    let dst_ptr = base_ptr.add(dst_i * axis_byte_step);
                    match pad_coord(dst_i, before, len, mode) {
                        Some(src_rel) => {
                            let src_ptr = base_ptr.add((before + src_rel) * axis_byte_step);
                            dst_ptr.copy_from_nonoverlapping(src_ptr, slab_bytes);
                        }
                        None => fill_repeat(dst_ptr, fill_val, out_strides[ax], elem_size),
                    }
                }
            };
            if ax == 0 {
                run_slab(out);
            } else {
                let last_outer = prefix_shape[ax - 1];
                let last_step = prefix_strides[ax - 1] * elem_size as isize;
                lines(
                    &prefix_shape[..ax],
                    [&prefix_strides[..ax]],
                    |_, [at]| unsafe {
                        let base = out.offset(at * elem_size as isize);
                        for k in 0..last_outer {
                            run_slab(base.offset(k as isize * last_step));
                        }
                    },
                );
            }
        };

        if before > 0 {
            fill_outer(0, before, true);
        }
        if after > 0 {
            fill_outer(before + len, o_len, false);
        }
    }
}

/// Fills `count` elements at `dst` by repeating `elem` of `elem_size` bytes.
///
/// # Safety
/// `dst` must be writable for `count * elem_size` bytes and `elem` readable for `elem_size` bytes.
pub unsafe fn fill_repeat(dst: *mut u8, elem: *const u8, count: usize, elem_size: usize) {
    if count == 0 || elem_size == 0 {
        return;
    }
    unsafe {
        dst.copy_from_nonoverlapping(elem, elem_size);
        let total = count * elem_size;
        let mut filled = elem_size;
        while filled < total {
            let chunk = filled.min(total - filled);
            dst.add(filled).copy_from_nonoverlapping(dst, chunk);
            filled += chunk;
        }
    }
}

/// Fills C-contiguous `dst` of `dst_len` elements by repeating `src` cyclically in C order.
///
/// If `src` has 0 elements, zeros `dst`.
///
/// # Safety
/// `src` must be valid for strided reads and `dst` writable for `dst_len * elem_size` bytes.
pub unsafe fn resize_raw(
    src_shape: &[usize],
    src: *const u8,
    src_elem_strides: &[isize],
    dst: *mut u8,
    dst_len: usize,
    elem_size: usize,
) {
    if dst_len == 0 || elem_size == 0 {
        return;
    }
    let src_len: usize = src_shape.iter().product();
    if src_len == 0 {
        unsafe { dst.write_bytes(0, dst_len * elem_size) };
        return;
    }
    if dst_len >= src_len {
        unsafe {
            copy_strided_c(src_shape, src, src_elem_strides, dst, elem_size);
            let mut filled = src_len * elem_size;
            let total = dst_len * elem_size;
            while filled < total {
                let chunk = filled.min(total - filled);
                dst.add(filled).copy_from_nonoverlapping(dst, chunk);
                filled += chunk;
            }
        }
        return;
    }
    // `dst_len < src_len`: copy the first `dst_len` C-order elements.
    let ndim = src_shape.len();
    if ndim == 0 {
        unsafe { dst.copy_from_nonoverlapping(src, elem_size) };
        return;
    }
    let inner = src_shape[ndim - 1];
    let step = src_elem_strides[ndim - 1];
    let mut written = 0usize;
    lines(src_shape, [src_elem_strides], |_, [start]| unsafe {
        if written >= dst_len {
            return;
        }
        let take = inner.min(dst_len - written);
        let row = src.offset(start * elem_size as isize);
        if step == 1 {
            dst.add(written * elem_size)
                .copy_from_nonoverlapping(row, take * elem_size);
        } else {
            for i in 0..take {
                dst.add((written + i) * elem_size).copy_from_nonoverlapping(
                    row.offset(i as isize * step * elem_size as isize),
                    elem_size,
                );
            }
        }
        written += take;
    });
}

/// Finds non-zero slice `[start, end)` bounds along each axis in `axes` for `trim_zeros`.
///
/// # Safety
/// `a` must be valid for reads matching `shape` and `elem_strides`.
pub unsafe fn trim_bounds<T: Element>(
    shape: &[usize],
    a: (*const T, &[isize]),
    axes: &[usize],
    front: bool,
    back: bool,
) -> Vec<(usize, usize)> {
    let mut bounds: Vec<(usize, usize)> = shape.iter().map(|&n| (0, n)).collect();
    if shape.contains(&0) {
        return bounds;
    }
    for &ax in axes {
        let len = shape[ax];
        let mut s = 0usize;
        let mut e = len;
        let has_nonzero = |idx: usize| -> bool {
            let mut sub_shape = [1usize; MAX_NDIM];
            let mut sub_strides = [0isize; MAX_NDIM];
            let mut k = 0usize;
            for (d, (&dim, &st)) in shape.iter().zip(a.1.iter()).enumerate() {
                if d != ax {
                    sub_shape[k] = dim;
                    sub_strides[k] = st;
                    k += 1;
                }
            }
            let base = unsafe { a.0.offset(idx as isize * a.1[ax]) };
            if k == 0 {
                return unsafe { (*base).truthy() };
            }
            let mut found = false;
            let last_n = sub_shape[k - 1];
            let last_st = sub_strides[k - 1];
            lines(&sub_shape[..k], [&sub_strides[..k]], |_, [at]| unsafe {
                if found {
                    return;
                }
                let p = base.offset(at);
                for i in 0..last_n {
                    if (*p.offset(i as isize * last_st)).truthy() {
                        found = true;
                        return;
                    }
                }
            });
            found
        };
        if front {
            while s < e && !has_nonzero(s) {
                s += 1;
            }
        }
        if back {
            while e > s && !has_nonzero(e - 1) {
                e -= 1;
            }
        }
        bounds[ax] = (s, e);
    }
    bounds
}

/// Computes `(out_shape, out_byte_strides, start_byte_offset)` for `diagonal`.
///
/// Returns `None` if `axis1 == axis2` or axes are out of bounds for `shape.len() >= 2`.
pub fn diagonal_layout(
    shape: &[usize],
    byte_strides: &[isize],
    offset: isize,
    axis1: usize,
    axis2: usize,
) -> Option<(Vec<usize>, Vec<isize>, isize)> {
    let ndim = shape.len();
    if ndim < 2 || axis1 >= ndim || axis2 >= ndim || axis1 == axis2 {
        return None;
    }
    let n1 = shape[axis1] as isize;
    let n2 = shape[axis2] as isize;
    let diag_len = if offset >= 0 {
        (n2 - offset).min(n1).max(0) as usize
    } else {
        (n1 + offset).min(n2).max(0) as usize
    };
    let byte_offset = if diag_len == 0 {
        0
    } else if offset >= 0 {
        offset * byte_strides[axis2]
    } else {
        (-offset) * byte_strides[axis1]
    };
    let mut new_shape = Vec::with_capacity(ndim - 1);
    let mut new_strides = Vec::with_capacity(ndim - 1);
    for d in 0..ndim {
        if d != axis1 && d != axis2 {
            new_shape.push(shape[d]);
            new_strides.push(byte_strides[d]);
        }
    }
    new_shape.push(diag_len);
    new_strides.push(byte_strides[axis1] + byte_strides[axis2]);
    Some((new_shape, new_strides, byte_offset))
}

/// Fills the main diagonal of an array of `ndim >= 2` cyclically from `val[0..val_len]`.
///
/// # Safety
/// `data` must be writable across the diagonal entries of `shape` / `byte_strides` and `val` must
/// be valid for `val_len * elem_size` bytes.
pub unsafe fn fill_diagonal_raw(
    shape: &[usize],
    mut data: *mut u8,
    byte_strides: &[isize],
    val: *const u8,
    val_len: usize,
    elem_size: usize,
    wrap: bool,
) {
    let ndim = shape.len();
    if ndim < 2 || val_len == 0 || elem_size == 0 || shape.contains(&0) {
        return;
    }
    let diag_step: isize = byte_strides.iter().sum();
    if ndim == 2 {
        let step_rows = if wrap { shape[1] + 1 } else { shape[0] };
        let mut r = 0usize;
        let mut k = 0usize;
        while r < shape[0] {
            let count = (shape[0] - r).min(shape[1]);
            let base = unsafe { data.offset(r as isize * byte_strides[0]) };
            for i in 0..count {
                let src = unsafe { val.add((k % val_len) * elem_size) };
                unsafe {
                    base.offset(i as isize * diag_step)
                        .copy_from_nonoverlapping(src, elem_size);
                }
                k += 1;
            }
            if !wrap {
                break;
            }
            r += step_rows;
        }
        return;
    }
    let count = *shape.iter().min().unwrap_or(&0);
    for i in 0..count {
        let src = unsafe { val.add((i % val_len) * elem_size) };
        unsafe {
            data.copy_from_nonoverlapping(src, elem_size);
            data = data.offset(diag_step);
        }
    }
}

/// Normalizes coordinate `i` along an axis of length `len` according to `mode`.
pub fn resolve_index(
    i: i64,
    len: usize,
    mode: IndexMode,
) -> core::result::Result<usize, IndexError> {
    if len == 0 {
        return Err(IndexError);
    }
    match mode {
        IndexMode::Raise => {
            if i < 0 || i as usize >= len {
                Err(IndexError)
            } else {
                Ok(i as usize)
            }
        }
        IndexMode::Wrap => Ok(i.rem_euclid(len as i64) as usize),
        IndexMode::Clip => Ok(i.clamp(0, len as i64 - 1) as usize),
    }
}

/// Converts multi-dimensional coordinate arrays into flat linear indices.
pub fn ravel_multi_index_raw(
    multi_index: &[&[i64]],
    dims: &[usize],
    mode: IndexMode,
    f_order: bool,
    out: &mut [i64],
) -> core::result::Result<(), IndexError> {
    if multi_index.len() != dims.len() || dims.is_empty() {
        return Err(IndexError);
    }
    let n = out.len();
    let ndim = dims.len();
    // NumPy refuses dims whose size does not fit in `intp`.
    dims.iter()
        .try_fold(1usize, |a, &b| a.checked_mul(b))
        .filter(|&n| n <= isize::MAX as usize)
        .ok_or(IndexError)?;
    let mut strides = vec![1usize; ndim];
    if f_order {
        for d in 1..ndim {
            strides[d] = strides[d - 1].checked_mul(dims[d - 1]).ok_or(IndexError)?;
        }
    } else {
        for d in (0..ndim - 1).rev() {
            strides[d] = strides[d + 1].checked_mul(dims[d + 1]).ok_or(IndexError)?;
        }
    }
    for (k, slot) in out.iter_mut().enumerate().take(n) {
        let mut flat = 0usize;
        for d in 0..ndim {
            let coord = resolve_index(multi_index[d][k], dims[d], mode)?;
            flat += coord * strides[d];
        }
        *slot = flat as i64;
    }
    Ok(())
}

/// Converts flat linear indices into multi-dimensional coordinate columns.
pub fn unravel_index_raw(
    indices: &[i64],
    shape: &[usize],
    f_order: bool,
    outs: &mut [Vec<i64>],
) -> core::result::Result<(), IndexError> {
    if shape.len() != outs.len() {
        return Err(IndexError);
    }
    let total: usize = shape
        .iter()
        .try_fold(1usize, |a, &b| a.checked_mul(b))
        .filter(|&n| n <= isize::MAX as usize)
        .ok_or(IndexError)?;
    for col in outs.iter_mut() {
        col.clear();
        col.reserve(indices.len());
    }
    for &idx in indices {
        if idx < 0 || idx as usize >= total {
            return Err(IndexError);
        }
        let mut rem = idx as usize;
        if f_order {
            for (d, &dim) in shape.iter().enumerate() {
                outs[d].push((rem % dim) as i64);
                rem /= dim;
            }
        } else {
            for (d, &dim) in shape.iter().enumerate().rev() {
                outs[d].push((rem % dim) as i64);
                rem /= dim;
            }
        }
    }
    Ok(())
}

/// Gathers values along `axis` at per-element `indices` (supporting negative indices and non-axis
/// broadcasting) into C-contiguous `out`.
///
/// Returns `false` if any index is out of `[-dim, dim)`.
///
/// # Safety
/// Pointers and element strides must match `out_shape`, `arr_elem_strides`, `idx_elem_strides`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn take_along_axis_raw(
    out_shape: &[usize],
    axis: usize,
    arr_axis_len: usize,
    arr: (*const u8, &[isize]),
    idx: (*const i64, &[isize]),
    out: *mut u8,
    elem_size: usize,
) -> bool {
    if out_shape.contains(&0) || elem_size == 0 {
        return true;
    }
    let ndim = out_shape.len();
    let arr_step = arr.1[axis] * elem_size as isize;
    let idx_step = idx.1[axis];
    let mut out_strides = [1usize; MAX_NDIM];
    for d in (0..ndim - 1).rev() {
        out_strides[d] = out_strides[d + 1] * out_shape[d + 1];
    }
    let out_step = out_strides[axis] * elem_size;
    // One axis more than `ndim`: `lines` leaves the last axis to us, and that is this unit one.
    let mut outer_shape = [1usize; MAX_NDIM + 1];
    let mut arr_outer = [0isize; MAX_NDIM + 1];
    let mut idx_outer = [0isize; MAX_NDIM + 1];
    let mut out_outer = [0isize; MAX_NDIM + 1];
    for d in 0..ndim {
        if d != axis {
            outer_shape[d] = out_shape[d];
            arr_outer[d] = arr.1[d];
            idx_outer[d] = idx.1[d];
            out_outer[d] = out_strides[d] as isize;
        }
    }
    let mut ok = true;
    let lane = out_shape[axis];
    lines(
        &outer_shape[..=ndim],
        [
            &arr_outer[..=ndim],
            &idx_outer[..=ndim],
            &out_outer[..=ndim],
        ],
        |_, at| unsafe {
            if !ok {
                return;
            }
            let ap = arr.0.offset(at[0] * elem_size as isize);
            let ip = idx.0.offset(at[1]);
            let op = out.offset(at[2] * elem_size as isize);
            for k in 0..lane as isize {
                let mut i = *ip.offset(k * idx_step);
                if i < 0 {
                    i += arr_axis_len as isize as i64;
                }
                if i < 0 || i as usize >= arr_axis_len {
                    ok = false;
                    return;
                }
                op.offset(k * out_step as isize)
                    .copy_from_nonoverlapping(ap.offset(i as isize * arr_step), elem_size);
            }
        },
    );
    ok
}

/// Scatters `values` into `arr` along `axis` at per-element `indices`.
///
/// Returns `false` if any index is out of `[-dim, dim)`.
///
/// # Safety
/// Pointers and element strides must match `iter_shape` (`arr` and `idx` non-axis broadcast shape).
#[allow(clippy::too_many_arguments)]
pub unsafe fn put_along_axis_raw(
    iter_shape: &[usize],
    axis: usize,
    arr_axis_len: usize,
    arr: (*mut u8, &[isize]),
    idx: (*const i64, &[isize]),
    vals: (*const u8, &[isize]),
    elem_size: usize,
) -> bool {
    if iter_shape.contains(&0) || elem_size == 0 {
        return true;
    }
    let ndim = iter_shape.len();
    let arr_step = arr.1[axis] * elem_size as isize;
    let idx_step = idx.1[axis];
    let val_step = vals.1[axis] * elem_size as isize;
    // One axis more than `ndim`: `lines` leaves the last axis to us, and that is this unit one.
    let mut outer_shape = [1usize; MAX_NDIM + 1];
    let mut arr_outer = [0isize; MAX_NDIM + 1];
    let mut idx_outer = [0isize; MAX_NDIM + 1];
    let mut val_outer = [0isize; MAX_NDIM + 1];
    for d in 0..ndim {
        if d != axis {
            outer_shape[d] = iter_shape[d];
            arr_outer[d] = arr.1[d];
            idx_outer[d] = idx.1[d];
            val_outer[d] = vals.1[d];
        }
    }
    let mut ok = true;
    let lane = iter_shape[axis];
    lines(
        &outer_shape[..=ndim],
        [
            &arr_outer[..=ndim],
            &idx_outer[..=ndim],
            &val_outer[..=ndim],
        ],
        |_, at| unsafe {
            if !ok {
                return;
            }
            let ap = arr.0.offset(at[0] * elem_size as isize);
            let ip = idx.0.offset(at[1]);
            let vp = vals.0.offset(at[2] * elem_size as isize);
            for k in 0..lane as isize {
                let mut i = *ip.offset(k * idx_step);
                if i < 0 {
                    i += arr_axis_len as i64;
                }
                if i < 0 || i as usize >= arr_axis_len {
                    ok = false;
                    return;
                }
                ap.offset(i as isize * arr_step)
                    .copy_from_nonoverlapping(vp.offset(k * val_step), elem_size);
            }
        },
    );
    ok
}

/// Packs boolean `0/1` flags (or typed truthy elements via a normalized `u8` mask) along `axis`
/// into `u8` bytes.
///
/// # Safety
/// `src` is readable strided by `src_strides` (`T: Element`), `out` writable strided by
/// `out_strides` over `out_shape` (where `out_shape[axis] == shape[axis].div_ceil(8)`).
pub unsafe fn packbits_raw<T: Element>(
    shape: &[usize],
    axis: usize,
    src: (*const T, &[isize]),
    out: (*mut u8, &[isize]),
    bitorder: BitOrder,
) {
    if shape.contains(&0) {
        return;
    }
    let ndim = shape.len();
    let in_len = shape[axis];
    let out_len = in_len.div_ceil(8);
    let sa_step = src.1[axis];
    let so_step = out.1[axis];
    let mut outer = [1usize; MAX_NDIM];
    let mut src_outer = [0isize; MAX_NDIM];
    let mut out_outer = [0isize; MAX_NDIM];
    for d in 0..ndim {
        if d != axis {
            outer[d] = shape[d];
            src_outer[d] = src.1[d];
            out_outer[d] = out.1[d];
        }
    }
    lines(
        &outer[..ndim],
        [&src_outer[..ndim], &out_outer[..ndim]],
        |_, at| unsafe {
            let sp = src.0.offset(at[0]);
            let op = out.0.offset(at[1]);
            for b in 0..out_len {
                let mut byte = 0u8;
                let base = b * 8;
                let rem = (in_len - base).min(8);
                for j in 0..rem {
                    if (*sp.offset((base + j) as isize * sa_step)).truthy() {
                        let bit = match bitorder {
                            BitOrder::Big => 7 - j,
                            BitOrder::Little => j,
                        };
                        byte |= 1u8 << bit;
                    }
                }
                *op.offset(b as isize * so_step) = byte;
            }
        },
    );
}

/// Unpacks `u8` bytes along `axis` into `0/1` bytes in `out` (`out_axis_len` output bits per line).
///
/// # Safety
/// `src` (`u8`) and `out` (`u8`) must match `shape` / `out_axis_len` and their element strides.
pub unsafe fn unpackbits_raw(
    shape: &[usize],
    axis: usize,
    src: (*const u8, &[isize]),
    out_axis_len: usize,
    out: (*mut u8, &[isize]),
    bitorder: BitOrder,
) {
    if shape.contains(&0) || out_axis_len == 0 {
        return;
    }
    let ndim = shape.len();
    let in_len = shape[axis];
    let sa_step = src.1[axis];
    let so_step = out.1[axis];
    let mut outer = [1usize; MAX_NDIM];
    let mut src_outer = [0isize; MAX_NDIM];
    let mut out_outer = [0isize; MAX_NDIM];
    for d in 0..ndim {
        if d != axis {
            outer[d] = shape[d];
            src_outer[d] = src.1[d];
            out_outer[d] = out.1[d];
        }
    }
    let max_bits = in_len * 8;
    lines(
        &outer[..ndim],
        [&src_outer[..ndim], &out_outer[..ndim]],
        |_, at| unsafe {
            let sp = src.0.offset(at[0]);
            let op = out.0.offset(at[1]);
            let copy_bits = out_axis_len.min(max_bits);
            for bit_idx in 0..copy_bits {
                let byte = *sp.offset((bit_idx / 8) as isize * sa_step);
                let j = bit_idx % 8;
                let shift = match bitorder {
                    BitOrder::Big => 7 - j,
                    BitOrder::Little => j,
                };
                *op.offset(bit_idx as isize * so_step) = (byte >> shift) & 1;
            }
            for bit_idx in copy_bits..out_axis_len {
                *op.offset(bit_idx as isize * so_step) = 0;
            }
        },
    );
}
