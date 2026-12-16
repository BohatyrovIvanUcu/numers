//! Indexing, masking, nonzero, bincount, and histogram operations on [`DynArray`].

use std::sync::Arc;

use crate::DynArray;
use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::kernels::complex::Complex;
use crate::kernels::element::{Cast, Element, RawBool, Reduce};
use crate::kernels::index::{compress, histogram, nonzero as nonzero_raw, take as take_raw};
use crate::kernels::reduce::fold;
use crate::kernels::walk::binary;
use crate::layout::MAX_NDIM;
use crate::layout::Order;
use crate::shape_dyn::{memory_order, ravel, resolve_axis};

/// `numpy.intp` as a [`DType`].
pub const POSITION: DType = if size_of::<usize>() == 8 {
    DType::I64
} else {
    DType::I32
};

/// Dispatches over all real [`Reduce`] element types (`Bool..=F64`).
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

/// Dispatches over all [`Copy`] numeric types including complex (`Bool..=C128`).
macro_rules! with_numeric {
    ($dtype:expr, $t:ident => $body:expr, $else:expr) => {
        with_real!($dtype, $t => $body, match $dtype {
            DType::C64 => {
                type $t = Complex<f32>;
                $body
            }
            DType::C128 => {
                type $t = Complex<f64>;
                $body
            }
            _ => $else,
        })
    };
}

/// Scalar value for [`fill_mask`].
#[derive(Clone, Copy, Debug)]
pub enum FillValue<'a> {
    Array(&'a DynArray),
    Int(i64),
    Float(f64),
}

/// Extracts validated position indices along an axis of length `len` from an integer [`DynArray`].
pub fn places_from_array(x: &DynArray, len: usize) -> Result<Vec<usize>> {
    if !matches!(
        x.dtype(),
        DType::I8 | DType::I16 | DType::I32 | DType::I64 | DType::U8 | DType::U16 | DType::U32
    ) || memory_order(x) != Some(Order::C)
    {
        return Err(Error::InvalidValue);
    }
    let flat = ravel(x, Order::C)?;
    let n = flat.len();
    let mut at = Vec::with_capacity(n);
    macro_rules! read_idx {
        ($($d:ident $t:ty),*) => {
            match flat.dtype() {
                $(DType::$d => {
                    // SAFETY: `flat` is 1-D C-contiguous with `n` elements of `$t`.
                    let slice = unsafe { std::slice::from_raw_parts(flat.as_ptr().cast::<$t>(), n) };
                    for &v in slice {
                        let i = v as i64;
                        let pos = if i < 0 { i + len as i64 } else { i };
                        let pos = usize::try_from(pos).ok().filter(|&p| p < len).ok_or(
                            Error::IndexOutOfRange { index: i as isize, len },
                        )?;
                        at.push(pos);
                    }
                })*
                _ => return Err(Error::InvalidValue),
            }
        };
    }
    read_idx!(I8 i8, I16 i16, I32 i32, I64 i64, U8 u8, U16 u16, U32 u32);
    Ok(at)
}

/// Takes elements at `at` (reshaped to `at_shape`) along `axis` (or the flattened array when
/// `axis` is `None`).
pub fn take(
    a: &DynArray,
    at: &[usize],
    at_shape: &[usize],
    axis: Option<isize>,
) -> Result<DynArray> {
    let (src, ax) = match axis {
        None => (ravel(a, Order::C)?, 0usize),
        Some(ax) => (a.clone(), resolve_axis(ax, a.ndim())?),
    };
    let shape = src.shape();
    let len = shape[ax];
    if let Some(&bad) = at.iter().find(|&&i| i >= len) {
        return Err(Error::IndexOutOfRange {
            index: bad as isize,
            len,
        });
    }
    let mut out_shape = Vec::with_capacity(shape.len() - 1 + at_shape.len());
    out_shape.extend_from_slice(&shape[..ax]);
    out_shape.extend_from_slice(at_shape);
    out_shape.extend_from_slice(&shape[ax + 1..]);
    if out_shape.len() > MAX_NDIM {
        return Err(Error::TooManyDims(out_shape.len()));
    }
    let out = DynArray::zeros(src.dtype(), &out_shape, Order::C)?;
    let strides = src.element_strides();
    with_numeric!(
        src.dtype(),
        T => {
            // SAFETY: `src` and `out` have validated shapes and types, and `at` indices are `< len`.
            unsafe {
                take_raw::<T>(
                    shape,
                    ax,
                    (src.as_ptr().cast(), &strides[..shape.len()]),
                    at,
                    out.as_ptr().cast(),
                );
            }
            Ok(out)
        },
        Err(Error::InvalidValue)
    )
}

/// Counts how many elements of `a` are truthy.
pub fn count_nonzero(a: &DynArray) -> Result<usize> {
    let shape = a.shape();
    let strides = a.element_strides();
    let zeros = [0isize; MAX_NDIM];
    let zeros = &zeros[..shape.len()];
    let mut found = 0usize;
    with_real!(
        a.dtype(),
        T => {
            // SAFETY: `a` was checked on construction; `found` holds the scalar accumulator.
            unsafe {
                fold::<1, T, (), usize>(
                    shape,
                    (a.as_ptr().cast(), &strides[..shape.len()]),
                    (&(), zeros),
                    (&raw mut found, zeros),
                    |x, _| x.truthy() as usize,
                    |x, y| x + y,
                    usize::MAX,
                    usize::MAX,
                );
            }
            Ok(found)
        },
        Err(Error::InvalidValue)
    )
}

/// Returns the indices of truthy elements of `a`, one 1-D array per axis.
pub fn nonzero(a: &DynArray) -> Result<Vec<DynArray>> {
    if a.ndim() == 0 {
        return Err(Error::InvalidValue);
    }
    let count = count_nonzero(a)?;
    let shape = a.shape();
    let strides = a.element_strides();
    let mut cols = Vec::with_capacity(shape.len());
    for _ in shape {
        cols.push(DynArray::zeros(POSITION, &[count], Order::C)?);
    }
    let out_ptrs: Vec<*mut usize> = cols.iter().map(|c| c.as_ptr().cast()).collect();
    with_real!(
        a.dtype(),
        T => {
            // SAFETY: each column holds `count` elements of `usize` (matching `POSITION` size).
            unsafe {
                nonzero_raw::<T>(
                    shape,
                    (a.as_ptr().cast(), &strides[..shape.len()]),
                    count,
                    &out_ptrs,
                );
            }
            Ok(cols)
        },
        Err(Error::InvalidValue)
    )
}

/// Returns the indices of truthy elements in the flattened C-order array.
pub fn flatnonzero(a: &DynArray) -> Result<DynArray> {
    let flat = ravel(a, Order::C)?;
    let mut cols = nonzero(&flat)?;
    Ok(cols.pop().expect("1-D nonzero returns one column"))
}

/// Boolean mask selection (`a[mask]`).
pub fn select(a: &DynArray, mask: &DynArray) -> Result<DynArray> {
    if mask.dtype() != DType::Bool || mask.ndim() == 0 {
        return Err(Error::InvalidValue);
    }
    let shape = a.shape();
    if shape.get(..mask.ndim()) != Some(mask.shape()) {
        return Err(Error::ShapeMismatch);
    }
    if mask.ndim() < a.ndim() && memory_order(a) != Some(Order::C) {
        return Err(Error::InvalidValue);
    }
    let count = count_nonzero(mask)?;
    let mut out_shape = Vec::with_capacity(1 + a.ndim() - mask.ndim());
    out_shape.push(count);
    out_shape.extend_from_slice(&shape[mask.ndim()..]);
    let out = DynArray::zeros(a.dtype(), &out_shape, Order::C)?;
    let sa = a.element_strides();
    let sm = mask.element_strides();
    with_numeric!(
        a.dtype(),
        T => {
            // SAFETY: `a` and `mask` match on prefix shape, `out` has `count` blocks.
            unsafe {
                compress::<T>(
                    shape,
                    (a.as_ptr().cast(), &sa[..shape.len()]),
                    (mask.as_ptr().cast::<RawBool>(), &sm[..mask.ndim()]),
                    count,
                    out.as_ptr().cast(),
                );
            }
            Ok(out)
        },
        Err(Error::InvalidValue)
    )
}

/// Fancy indexing `a[key]` for a single boolean mask or integer index array.
pub fn get_fancy(a: &DynArray, key: &DynArray) -> Result<DynArray> {
    if a.ndim() == 0 {
        return Err(Error::InvalidValue);
    }
    if key.dtype() == DType::Bool {
        return select(a, key);
    }
    if a.ndim() > 1 && memory_order(a) != Some(Order::C) {
        return Err(Error::InvalidValue);
    }
    let at = places_from_array(key, a.shape()[0])?;
    take(a, &at, key.shape(), Some(0))
}

/// Byte extent `[lo, hi)` covered by `a`.
fn byte_extent(a: &DynArray) -> (usize, usize) {
    let base = a.as_ptr() as usize;
    if a.is_empty() {
        return (base, base);
    }
    let mut lo = base;
    let mut hi = base + a.dtype().size();
    for (&n, &s) in a.shape().iter().zip(a.strides()) {
        let span = s * (n as isize - 1);
        if span < 0 {
            lo = lo.wrapping_add_signed(span);
        } else {
            hi = hi.wrapping_add_signed(span);
        }
    }
    (lo, hi)
}

/// Writes a settled scalar `FillValue` into an 8-byte slot as `dtype`.
fn settle_scalar(value: FillValue<'_>, dtype: DType, slot: &mut u64) -> Result<()> {
    let ptr = (slot as *mut u64).cast::<u8>();
    match (value, dtype) {
        (FillValue::Array(v), _) => {
            if v.ndim() != 0 || v.dtype() != dtype {
                return Err(Error::InvalidValue);
            }
            // SAFETY: `v` is 0-D of size `dtype.size()` <= 8 for real types.
            unsafe { ptr.copy_from_nonoverlapping(v.as_ptr(), dtype.size()) };
            Ok(())
        }
        (FillValue::Float(v), DType::F64) => {
            unsafe { ptr.cast::<f64>().write(v) };
            Ok(())
        }
        (FillValue::Float(v), DType::F32) => {
            let x = v as f32;
            if !(x.is_normal() || x as f64 == v || v.is_nan()) {
                return Err(Error::InvalidValue);
            }
            unsafe { ptr.cast::<f32>().write(x) };
            Ok(())
        }
        (FillValue::Float(_), _) | (FillValue::Int(_), DType::Bool) => Err(Error::InvalidValue),
        (FillValue::Int(v), DType::F32 | DType::F64) => {
            if v.unsigned_abs() > 1 << 53 {
                return Err(Error::InvalidValue);
            }
            if dtype == DType::F64 {
                unsafe { ptr.cast::<f64>().write(v as f64) };
            } else {
                unsafe { ptr.cast::<f32>().write(v as f32) };
            }
            Ok(())
        }
        (FillValue::Int(v), DType::I64) => {
            unsafe { ptr.cast::<i64>().write(v) };
            Ok(())
        }
        (FillValue::Int(v), DType::U64) => {
            let x = u64::try_from(v).map_err(|_| Error::InvalidValue)?;
            unsafe { ptr.cast::<u64>().write(x) };
            Ok(())
        }
        (FillValue::Int(v), DType::I32) => {
            let x = i32::try_from(v).map_err(|_| Error::InvalidValue)?;
            unsafe { ptr.cast::<i32>().write(x) };
            Ok(())
        }
        (FillValue::Int(v), DType::U32) => {
            let x = u32::try_from(v).map_err(|_| Error::InvalidValue)?;
            unsafe { ptr.cast::<u32>().write(x) };
            Ok(())
        }
        (FillValue::Int(v), DType::I16) => {
            let x = i16::try_from(v).map_err(|_| Error::InvalidValue)?;
            unsafe { ptr.cast::<i16>().write(x) };
            Ok(())
        }
        (FillValue::Int(v), DType::U16) => {
            let x = u16::try_from(v).map_err(|_| Error::InvalidValue)?;
            unsafe { ptr.cast::<u16>().write(x) };
            Ok(())
        }
        (FillValue::Int(v), DType::I8) => {
            let x = i8::try_from(v).map_err(|_| Error::InvalidValue)?;
            unsafe { ptr.cast::<i8>().write(x) };
            Ok(())
        }
        (FillValue::Int(v), DType::U8) => {
            let x = u8::try_from(v).map_err(|_| Error::InvalidValue)?;
            unsafe { ptr.cast::<u8>().write(x) };
            Ok(())
        }
        _ => Err(Error::InvalidValue),
    }
}

/// `a[mask] = value` for a boolean mask `mask` and a scalar `value`.
pub fn fill_mask(a: &DynArray, mask: &DynArray, value: FillValue<'_>) -> Result<()> {
    if !a.is_writeable() || mask.dtype() != DType::Bool || mask.ndim() == 0 {
        return Err(Error::InvalidValue);
    }
    let shape = a.shape();
    if shape.get(..mask.ndim()) != Some(mask.shape()) {
        return Err(Error::ShapeMismatch);
    }
    let repeats = (0..a.ndim()).any(|i| shape[i] > 1 && a.strides()[i] == 0);
    if repeats {
        return Err(Error::InvalidValue);
    }
    let mut slot = 0u64;
    settle_scalar(value, a.dtype(), &mut slot)?;
    let mask_owned;
    let mask = if Arc::ptr_eq(a.storage(), mask.storage()) {
        let (lo, hi) = byte_extent(a);
        let (from, to) = byte_extent(mask);
        if from < hi && lo < to {
            mask_owned = mask.copy(Order::C);
            &mask_owned
        } else {
            mask
        }
    } else {
        mask
    };
    let sa = a.element_strides();
    let mut sm = [0isize; MAX_NDIM];
    sm[..mask.ndim()].copy_from_slice(&mask.element_strides()[..mask.ndim()]);
    let ptr = (&raw const slot).cast::<u8>();
    with_real!(
        a.dtype(),
        T => {
            // SAFETY: `slot` holds an initialized `T`, `a` is writeable with no repeats, and
            // `mask` does not overlap `a`.
            unsafe {
                let val = *ptr.cast::<T>();
                let dst = a.as_ptr().cast::<T>();
                binary::<T, RawBool, T>(
                    shape,
                    (dst, &sa[..shape.len()]),
                    (mask.as_ptr().cast::<RawBool>(), &sm[..shape.len()]),
                    (dst, &sa[..shape.len()]),
                    |x, hit| if hit.into() { val } else { x },
                );
            }
            Ok(())
        },
        Err(Error::InvalidValue)
    )
}

/// Counts occurrences of non-negative integer values in 1-D `x`.
pub fn bincount(x: &DynArray, weights: Option<&DynArray>, minlength: usize) -> Result<DynArray> {
    if x.ndim() != 1
        || x.is_empty()
        || !matches!(
            x.dtype(),
            DType::Bool
                | DType::I8
                | DType::U8
                | DType::I16
                | DType::U16
                | DType::I32
                | DType::U32
                | DType::I64
        )
    {
        return Err(Error::InvalidValue);
    }
    let n = x.len();
    let x_i64 = x.astype(DType::I64)?;
    let step = x_i64.element_strides()[0];
    let x_ptr = x_i64.as_ptr().cast::<i64>();
    let values = || (0..n as isize).map(|i| unsafe { *x_ptr.offset(i * step) });
    let (low, high) = values().fold((0i64, 0i64), |(l, h), v| (v.min(l), v.max(h)));
    if low < 0 {
        return Err(Error::InvalidValue);
    }
    let length = (high as usize + 1).max(minlength);
    match weights {
        None => {
            let out = DynArray::zeros(POSITION, &[length], Order::C)?;
            let out_ptr = out.as_ptr().cast::<usize>();
            for v in values() {
                // SAFETY: `0 <= v < length`.
                unsafe { *out_ptr.add(v as usize) += 1 };
            }
            Ok(out)
        }
        Some(w) => {
            if w.shape() != x.shape()
                || matches!(w.dtype(), DType::C64 | DType::C128 | DType::Opaque { .. })
            {
                return Err(Error::ShapeMismatch);
            }
            let w_f64 = w.astype(DType::F64)?;
            let w_step = w_f64.element_strides()[0];
            let w_ptr = w_f64.as_ptr().cast::<f64>();
            let out = DynArray::zeros(DType::F64, &[length], Order::C)?;
            let out_ptr = out.as_ptr().cast::<f64>();
            for (i, v) in values().enumerate() {
                // SAFETY: `0 <= v < length` and `i < n`.
                unsafe { *out_ptr.add(v as usize) += *w_ptr.offset(i as isize * w_step) };
            }
            Ok(out)
        }
    }
}

/// Converts a vector of `usize` positions into a `POSITION`-typed [`DynArray`] with `shape`.
pub fn pos_vec_to_dyn(vec: Vec<usize>, shape: &[usize]) -> Result<DynArray> {
    if size_of::<usize>() == 8 {
        let v: Vec<i64> = vec.into_iter().map(|x| x as i64).collect();
        DynArray::from_vec(v, shape)
    } else {
        let v: Vec<i32> = vec.into_iter().map(|x| x as i32).collect();
        DynArray::from_vec(v, shape)
    }
}

/// Counts elements of `a` into evenly spaced bins defined by `edges`.
pub fn histogram_counts(a: &DynArray, edges: &DynArray) -> Result<DynArray> {
    if a.dtype() == DType::Bool
        || a.is_empty()
        || edges.ndim() != 1
        || edges.len() < 2
        || !edges.is_c_contiguous()
    {
        return Err(Error::InvalidValue);
    }
    let edge_dtype = if a.dtype() == DType::F32 {
        DType::F32
    } else {
        DType::F64
    };
    if edges.dtype() != edge_dtype {
        return Err(Error::InvalidValue);
    }
    let n_bins = edges.len() - 1;
    let mut counts = vec![0usize; n_bins];
    let shape = a.shape();
    let strides = a.element_strides();
    let exact;
    with_real!(
        a.dtype(),
        T => {
            // SAFETY: `edges` is contiguous of `<T as Reduce>::Mean` with `n_bins + 1` elements.
            unsafe {
                let edge_slice = std::slice::from_raw_parts(
                    edges.as_ptr().cast::<<T as Reduce>::Mean>(),
                    edges.len(),
                );
                let large = |x: &<T as Reduce>::Mean| {
                    Cast::<f64>::cast(*x).abs() >= (1u64 << 53) as f64
                };
                exact = T::FLOAT || !edge_slice.iter().any(large);
                histogram::<T>(
                    shape,
                    (a.as_ptr().cast::<T>(), &strides[..shape.len()]),
                    edge_slice,
                    &mut counts,
                );
            }
            if !exact {
                return Err(Error::InvalidValue);
            }
            pos_vec_to_dyn(counts, &[n_bins])
        },
        Err(Error::InvalidValue)
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dtype::Item;

    fn arr<T: Item>(v: Vec<T>, shape: &[usize]) -> DynArray {
        DynArray::from_vec(v, shape).unwrap()
    }

    #[test]
    fn take_select_and_fill() {
        let a = arr(vec![10i32, 20, 30, 40, 50, 60], &[2, 3]);
        let t = take(&a, &[2, 0], &[2], Some(1)).unwrap();
        assert_eq!(t.shape(), &[2, 2]);
        assert_eq!(t.to_vec::<i32>().unwrap(), [30, 10, 60, 40]);

        let mask = arr(vec![RawBool(0), RawBool(1)], &[2]);
        let s = select(&a, &mask).unwrap();
        assert_eq!(s.shape(), &[1, 3]);
        assert_eq!(s.to_vec::<i32>().unwrap(), [40, 50, 60]);

        fill_mask(&a, &mask, FillValue::Int(99)).unwrap();
        assert_eq!(a.to_vec::<i32>().unwrap(), [10, 20, 30, 99, 99, 99]);

        // Overlapping self-mask: `b[b] = False`
        let b = arr(vec![RawBool(1), RawBool(0), RawBool(1)], &[3]);
        fill_mask(&b, &b, FillValue::Array(&arr(vec![RawBool(0)], &[]))).unwrap();
        assert!(b.to_vec::<RawBool>().unwrap() == [RawBool(0); 3]);
    }

    #[test]
    fn nonzero_bincount_and_histogram() {
        let a = arr(vec![0i32, 5, 7, 0], &[2, 2]);
        assert_eq!(count_nonzero(&a).unwrap(), 2);
        let cols = nonzero(&a).unwrap();
        assert_eq!(cols[0].to_vec::<i64>().unwrap(), [0, 1]);
        assert_eq!(cols[1].to_vec::<i64>().unwrap(), [1, 0]);
        assert_eq!(flatnonzero(&a).unwrap().to_vec::<i64>().unwrap(), [1, 2]);

        let bc = bincount(&arr(vec![1i32, 3, 1], &[3]), None, 5).unwrap();
        assert_eq!(bc.to_vec::<i64>().unwrap(), [0, 2, 0, 1, 0]);

        let data = arr(vec![1.0f64, 2.0, 2.0, 5.0], &[4]);
        let edges = arr(vec![1.0f64, 3.0, 5.0], &[3]);
        let counts = histogram_counts(&data, &edges).unwrap();
        assert_eq!(counts.to_vec::<i64>().unwrap(), [3, 1]);
    }
}
