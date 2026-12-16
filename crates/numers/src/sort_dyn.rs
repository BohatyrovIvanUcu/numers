//! Sorting, partitioning, searching, running totals, quantiles, and unique elements on [`DynArray`].

use std::cell::Cell;

use crate::DynArray;
use crate::dtype::DType;
use crate::dtype::promote_types;
use crate::error::{Error, Result};
use crate::index_dyn::{POSITION, pos_vec_to_dyn};
use crate::kernels::element::{Cast, Element, Float, Number, RawBool, Reduce};
use crate::kernels::sort::{
    Side, accumulate as accumulate_raw, argpartition_rows, argsort_rows, distinct, distinct_all,
    distinct_counts, lerp, partition_rows, quantile_at, quantile_rows, search, sort_rows,
};
use crate::layout::MAX_NDIM;
use crate::layout::Order;
use crate::shape_dyn::{memory_order, ravel, resolve_axis};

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

fn is_float(d: DType) -> bool {
    matches!(d, DType::F32 | DType::F64)
}

/// The dtype NumPy uses for `cumsum`/`cumprod`.
pub fn sum_dtype(d: DType) -> Result<DType> {
    Ok(match d {
        DType::F32 | DType::F64 => d,
        DType::U8 | DType::U16 | DType::U32 | DType::U64 => DType::U64,
        DType::Bool | DType::I8 | DType::I16 | DType::I32 | DType::I64 => DType::I64,
        _ => return Err(Error::InvalidValue),
    })
}

fn resolve_kth(kth: &[isize], len: usize) -> Result<Vec<usize>> {
    let mut at = Vec::with_capacity(kth.len());
    for &i in kth {
        let pos = if i < 0 { i + len as isize } else { i };
        let pos = usize::try_from(pos)
            .ok()
            .filter(|&p| p < len)
            .ok_or(Error::IndexOutOfRange { index: i, len })?;
        at.push(pos);
    }
    at.sort_unstable();
    Ok(at)
}

fn prep_axis(a: &DynArray, axis: Option<isize>) -> Result<(DynArray, usize)> {
    match axis {
        None => Ok((ravel(a, Order::C)?, 0)),
        Some(ax) => Ok((a.clone(), resolve_axis(ax, a.ndim())?)),
    }
}

/// Sorts `a` along `axis` (or flattened when `None`), returning a new array.
pub fn sort(a: &DynArray, axis: Option<isize>, stable: bool) -> Result<DynArray> {
    let (src, ax) = prep_axis(a, axis)?;
    if stable && is_float(src.dtype()) {
        return Err(Error::InvalidValue);
    }
    let order = memory_order(&src).ok_or(Error::InvalidValue)?;
    let out = DynArray::zeros(src.dtype(), src.shape(), order)?;
    let sa = src.element_strides();
    let so = out.element_strides();
    let n = src.ndim();
    with_real!(
        src.dtype(),
        T => {
            // SAFETY: `src` and `out` share shape and dtype `T`.
            unsafe {
                sort_rows::<T>(
                    src.shape(),
                    ax,
                    (src.as_ptr().cast(), &sa[..n]),
                    (out.as_ptr().cast(), &so[..n]),
                );
            }
            Ok(out)
        },
        Err(Error::InvalidValue)
    )
}

/// Sorts `a` in place along `axis`.
pub fn sort_inplace(a: &DynArray, axis: isize, stable: bool) -> Result<()> {
    if !a.is_writeable() || (stable && is_float(a.dtype())) {
        return Err(Error::InvalidValue);
    }
    let shape = a.shape();
    if (0..a.ndim()).any(|i| shape[i] > 1 && a.strides()[i] == 0) {
        return Err(Error::InvalidValue);
    }
    let ax = resolve_axis(axis, a.ndim())?;
    let sa = a.element_strides();
    let n = a.ndim();
    with_real!(
        a.dtype(),
        T => {
            // SAFETY: `a` is writeable with no 0-stride repeats.
            unsafe {
                sort_rows::<T>(
                    shape,
                    ax,
                    (a.as_ptr().cast(), &sa[..n]),
                    (a.as_ptr().cast(), &sa[..n]),
                );
            }
            Ok(())
        },
        Err(Error::InvalidValue)
    )
}

/// Returns indices that sort `a` along `axis` (always stable).
pub fn argsort(a: &DynArray, axis: Option<isize>) -> Result<DynArray> {
    let (src, ax) = prep_axis(a, axis)?;
    let out = DynArray::zeros(POSITION, src.shape(), Order::C)?;
    let sa = src.element_strides();
    let so = out.element_strides();
    let n = src.ndim();
    with_real!(
        src.dtype(),
        T => {
            // SAFETY: `src` holds `T` and `out` holds `usize` (`POSITION`).
            unsafe {
                argsort_rows::<T>(
                    src.shape(),
                    ax,
                    (src.as_ptr().cast(), &sa[..n]),
                    (out.as_ptr().cast(), &so[..n]),
                );
            }
            Ok(out)
        },
        Err(Error::InvalidValue)
    )
}

/// Partitions `a` at `kth` along `axis`, returning a new array.
pub fn partition(a: &DynArray, kth: &[isize], axis: Option<isize>) -> Result<DynArray> {
    let (src, ax) = prep_axis(a, axis)?;
    let at = resolve_kth(kth, src.shape()[ax])?;
    let order = memory_order(&src).ok_or(Error::InvalidValue)?;
    let out = DynArray::zeros(src.dtype(), src.shape(), order)?;
    let sa = src.element_strides();
    let so = out.element_strides();
    let n = src.ndim();
    with_real!(
        src.dtype(),
        T => {
            // SAFETY: `src` and `out` share shape and dtype `T`, `at` indices are `< shape[ax]`.
            unsafe {
                partition_rows::<T>(
                    src.shape(),
                    ax,
                    &at,
                    (src.as_ptr().cast(), &sa[..n]),
                    (out.as_ptr().cast(), &so[..n]),
                );
            }
            Ok(out)
        },
        Err(Error::InvalidValue)
    )
}

/// Partitions `a` in place at `kth` along `axis`.
pub fn partition_inplace(a: &DynArray, kth: &[isize], axis: isize) -> Result<()> {
    if !a.is_writeable() {
        return Err(Error::InvalidValue);
    }
    let shape = a.shape();
    if (0..a.ndim()).any(|i| shape[i] > 1 && a.strides()[i] == 0) {
        return Err(Error::InvalidValue);
    }
    let ax = resolve_axis(axis, a.ndim())?;
    let at = resolve_kth(kth, shape[ax])?;
    let sa = a.element_strides();
    let n = a.ndim();
    with_real!(
        a.dtype(),
        T => {
            // SAFETY: `a` is writeable with no 0-stride repeats, `at` indices are `< shape[ax]`.
            unsafe {
                partition_rows::<T>(
                    shape,
                    ax,
                    &at,
                    (a.as_ptr().cast(), &sa[..n]),
                    (a.as_ptr().cast(), &sa[..n]),
                );
            }
            Ok(())
        },
        Err(Error::InvalidValue)
    )
}

/// Returns indices that partition `a` at `kth` along `axis`.
pub fn argpartition(a: &DynArray, kth: &[isize], axis: Option<isize>) -> Result<DynArray> {
    let (src, ax) = prep_axis(a, axis)?;
    let at = resolve_kth(kth, src.shape()[ax])?;
    let out = DynArray::zeros(POSITION, src.shape(), Order::C)?;
    let sa = src.element_strides();
    let so = out.element_strides();
    let n = src.ndim();
    with_real!(
        src.dtype(),
        T => {
            // SAFETY: `src` holds `T` and `out` holds `usize` (`POSITION`), `at` valid.
            unsafe {
                argpartition_rows::<T>(
                    src.shape(),
                    ax,
                    &at,
                    (src.as_ptr().cast(), &sa[..n]),
                    (out.as_ptr().cast(), &so[..n]),
                );
            }
            Ok(out)
        },
        Err(Error::InvalidValue)
    )
}

/// Running sum (`multiply = false`) or product (`multiply = true`) along `axis`.
pub fn accumulate(a: &DynArray, axis: Option<isize>, multiply: bool) -> Result<DynArray> {
    let (src, ax) = prep_axis(a, axis)?;
    let out_dtype = sum_dtype(src.dtype())?;
    let order = memory_order(&src).ok_or(Error::InvalidValue)?;
    let out = DynArray::zeros(out_dtype, src.shape(), order)?;
    let sa = src.element_strides();
    let so = out.element_strides();
    let n = src.ndim();
    with_real!(
        src.dtype(),
        T => {
            type Sum = <T as Reduce>::Sum;
            // SAFETY: `src` holds `T` and `out` holds `Sum`, matching shape.
            unsafe {
                let src_p = (src.as_ptr().cast_const().cast::<T>(), &sa[..n]);
                let out_p = (out.as_ptr().cast::<Sum>(), &so[..n]);
                if multiply {
                    accumulate_raw::<T, Sum>(src.shape(), ax, src_p, out_p, Sum::multiply);
                } else {
                    accumulate_raw::<T, Sum>(src.shape(), ax, src_p, out_p, Sum::add);
                }
            }
            Ok(out)
        },
        Err(Error::InvalidValue)
    )
}

/// Value input to [`searchsorted`].
#[derive(Clone, Copy, Debug)]
pub enum SearchValue<'a> {
    Array(&'a DynArray),
    Int(i64),
    Float(f64),
}

fn settle_scalar_slot(v: SearchValue<'_>, dtype: DType, slot: &mut u64) -> Result<()> {
    let ptr = (slot as *mut u64).cast::<u8>();
    match (v, dtype) {
        (SearchValue::Float(x), DType::F64) => {
            unsafe { ptr.cast::<f64>().write(x) };
            Ok(())
        }
        (SearchValue::Float(x), DType::F32) => {
            let f = x as f32;
            if !(f.is_normal() || f as f64 == x || x.is_nan()) {
                return Err(Error::InvalidValue);
            }
            unsafe { ptr.cast::<f32>().write(f) };
            Ok(())
        }
        (SearchValue::Float(_), _) | (SearchValue::Int(_), DType::Bool) => Err(Error::InvalidValue),
        (SearchValue::Int(x), DType::F32 | DType::F64) => {
            if x.unsigned_abs() > 1 << 53 {
                return Err(Error::InvalidValue);
            }
            if dtype == DType::F64 {
                unsafe { ptr.cast::<f64>().write(x as f64) };
            } else {
                unsafe { ptr.cast::<f32>().write(x as f32) };
            }
            Ok(())
        }
        (SearchValue::Int(x), DType::I64) => {
            unsafe { ptr.cast::<i64>().write(x) };
            Ok(())
        }
        (SearchValue::Int(x), DType::U64) => {
            let u = u64::try_from(x).map_err(|_| Error::InvalidValue)?;
            unsafe { ptr.cast::<u64>().write(u) };
            Ok(())
        }
        (SearchValue::Int(x), DType::I32) => {
            let u = i32::try_from(x).map_err(|_| Error::InvalidValue)?;
            unsafe { ptr.cast::<i32>().write(u) };
            Ok(())
        }
        (SearchValue::Int(x), DType::U32) => {
            let u = u32::try_from(x).map_err(|_| Error::InvalidValue)?;
            unsafe { ptr.cast::<u32>().write(u) };
            Ok(())
        }
        (SearchValue::Int(x), DType::I16) => {
            let u = i16::try_from(x).map_err(|_| Error::InvalidValue)?;
            unsafe { ptr.cast::<i16>().write(u) };
            Ok(())
        }
        (SearchValue::Int(x), DType::U16) => {
            let u = u16::try_from(x).map_err(|_| Error::InvalidValue)?;
            unsafe { ptr.cast::<u16>().write(u) };
            Ok(())
        }
        (SearchValue::Int(x), DType::I8) => {
            let u = i8::try_from(x).map_err(|_| Error::InvalidValue)?;
            unsafe { ptr.cast::<i8>().write(u) };
            Ok(())
        }
        (SearchValue::Int(x), DType::U8) => {
            let u = u8::try_from(x).map_err(|_| Error::InvalidValue)?;
            unsafe { ptr.cast::<u8>().write(u) };
            Ok(())
        }
        _ => Err(Error::InvalidValue),
    }
}

/// Finds insertion indices in 1-D sorted `a` for each element of `v`.
pub fn searchsorted(a: &DynArray, v: SearchValue<'_>, side: Side) -> Result<DynArray> {
    if a.ndim() != 1 || matches!(a.dtype(), DType::C64 | DType::C128 | DType::Opaque { .. }) {
        return Err(Error::InvalidValue);
    }
    let common = match v {
        SearchValue::Array(va) => promote_types(a.dtype(), va.dtype())?,
        SearchValue::Int(_) => {
            if a.dtype() == DType::Bool {
                DType::I64
            } else {
                a.dtype()
            }
        }
        SearchValue::Float(_) => {
            if is_float(a.dtype()) {
                a.dtype()
            } else {
                DType::F64
            }
        }
    };
    let a = a.astype(common)?;
    let mut slot = 0u64;
    let owned_v;
    let (v_shape, v_ptr, v_strides): (&[usize], *const u8, [isize; MAX_NDIM]) = match v {
        SearchValue::Array(va) => {
            owned_v = va.astype(common)?;
            (
                owned_v.shape(),
                owned_v.as_ptr().cast_const(),
                owned_v.element_strides_buf(),
            )
        }
        scalar => {
            settle_scalar_slot(scalar, common, &mut slot)?;
            (&[], (&raw const slot).cast(), [0; MAX_NDIM])
        }
    };
    let out = DynArray::zeros(POSITION, v_shape, Order::C)?;
    let so = out.element_strides();
    let n = a.shape()[0];
    let step = a.element_strides()[0];
    let v_ndim = v_shape.len();
    with_real!(
        common,
        T => {
            // SAFETY: `a` and `v` have type `T`, `out` has `usize` (`POSITION`), shapes valid.
            unsafe {
                let get = |i: usize| *a.as_ptr().cast::<T>().offset(i as isize * step);
                search::<T>(
                    n,
                    get,
                    side,
                    v_shape,
                    (v_ptr.cast::<T>(), &v_strides[..v_ndim]),
                    (out.as_ptr().cast(), &so[..v_ndim]),
                );
            }
            Ok(out)
        },
        Err(Error::InvalidValue)
    )
}

/// Helper running `f` on every sorted row of `a` along `axis`, returning an error on NaN or non-C
/// layout.
fn from_rows<T: Reduce, O: crate::Element>(
    a: &DynArray,
    axis: usize,
    at: &[usize],
    out_dtype: DType,
    front: &[usize],
    f: impl Fn(&dyn Fn(usize) -> T, *mut O, isize),
) -> Result<DynArray> {
    if memory_order(a) != Some(Order::C) {
        return Err(Error::InvalidValue);
    }
    let shape = a.shape();
    let strides = a.element_strides();
    let mut left = front.to_vec();
    left.extend((0..a.ndim()).filter(|&i| i != axis).map(|i| shape[i]));
    if left.len() > MAX_NDIM {
        return Err(Error::TooManyDims(left.len()));
    }
    let out = DynArray::zeros(out_dtype, &left, Order::C)?;
    let so = out.element_strides();
    let mut rows = so[front.len()..left.len()].to_vec();
    rows.insert(axis, 0);
    let step = so.first().copied().unwrap_or(0);
    // SAFETY: `a` has `T`, `out` has `O`, and `rows` maps each row output to its slot.
    let clean = unsafe {
        quantile_rows::<T, O>(
            shape,
            axis,
            at,
            (a.as_ptr().cast::<T>(), &strides[..a.ndim()]),
            (out.as_ptr().cast::<O>(), &rows),
            |sorted, o| f(sorted, o, step),
        )
    };
    if !clean {
        return Err(Error::InvalidValue);
    }
    Ok(out)
}

/// Computes the median along `axis` (or flattened when `None`).
pub fn median(a: &DynArray, axis: Option<isize>) -> Result<DynArray> {
    let (src, ax) = prep_axis(a, axis)?;
    let n = src.shape()[ax];
    if n == 0 {
        return Err(Error::Empty);
    }
    let at = [(n - 1) / 2, n / 2];
    let out_dtype = if is_float(src.dtype()) {
        src.dtype()
    } else {
        DType::F64
    };
    with_real!(
        src.dtype(),
        T => {
            type Mean = <T as Reduce>::Mean;
            from_rows::<T, Mean>(&src, ax, &at, out_dtype, &[], |sorted, out, _| {
                let [low, high]: [Mean; 2] = at.map(|i| Cast::cast(sorted(i)));
                let low = Mean::default().add(low);
                // SAFETY: `out` points to a single `Mean` slot in the output `DynArray`.
                unsafe {
                    out.write(if at[0] == at[1] {
                        low
                    } else {
                        T::average(low.add(high), 2.0)
                    });
                }
            })
        },
        Err(Error::InvalidValue)
    )
}

/// Computes linear quantiles/percentiles along `axis` (or flattened when `None`).
pub fn quantiles(
    a: &DynArray,
    qs: &[f64],
    many: bool,
    percent: bool,
    axis: Option<isize>,
) -> Result<DynArray> {
    if a.dtype() == DType::Bool || qs.is_empty() {
        return Err(Error::InvalidValue);
    }
    let mut norm_q = Vec::with_capacity(qs.len());
    for &x in qs {
        let q = if percent { x / 100.0 } else { x };
        if !(0.0..=1.0).contains(&q) {
            return Err(Error::InvalidValue);
        }
        norm_q.push(q);
    }
    let (src, ax) = prep_axis(a, axis)?;
    let n = src.shape()[ax];
    if n == 0 {
        return Err(Error::Empty);
    }
    let places: Vec<_> = norm_q.iter().map(|&q| quantile_at(n, q)).collect();
    let mut at: Vec<_> = places.iter().flat_map(|p| [p.0, p.1]).collect();
    at.sort_unstable();
    let front: &[usize] = if many { &[norm_q.len()] } else { &[] };
    let overflow = Cell::new(false);
    macro_rules! run {
        ($($d:ident $t:ty,)*) => {
            match (src.dtype(), many) {
                $((DType::$d, _) => run!(@ $t, f64, DType::F64),)*
                (DType::F32, false) => run!(@ f32, f32, DType::F32),
                (DType::F32, true) => run!(@ f32, f64, DType::F64),
                (DType::F64, _) => run!(@ f64, f64, DType::F64),
                _ => return Err(Error::InvalidValue),
            }
        };
        (@ $t:ty, $o:ty, $out_dtype:expr) => {
            from_rows::<$t, $o>(&src, ax, &at, $out_dtype, front, |sorted, out, step| {
                for (i, &(low, high, t)) in places.iter().enumerate() {
                    let (a_val, b_val) = (sorted(low), sorted(high));
                    let difference = b_val.subtract(a_val) as $o;
                    if !<$t as Reduce>::FLOAT && (b_val as f64 - a_val as f64) != difference as f64 {
                        overflow.set(true);
                    }
                    let value = lerp::<$o>(
                        a_val as $o,
                        b_val as $o,
                        difference,
                        Float::from_f64(t),
                        Float::from_f64(1.0 - t),
                        t >= 0.5,
                    );
                    // SAFETY: `out` has room for `qs.len()` elements separated by `step`.
                    unsafe { out.offset(i as isize * step).write(value) };
                }
            })
        };
    }
    let res = run!(I8 i8, I16 i16, I32 i32, I64 i64, U8 u8, U16 u16, U32 u32, U64 u64,)?;
    if overflow.get() {
        return Err(Error::InvalidValue);
    }
    Ok(res)
}

/// Output of [`unique`].
#[derive(Debug)]
pub struct UniqueDyn {
    pub values: DynArray,
    pub indices: Option<DynArray>,
    pub inverse: Option<DynArray>,
    pub counts: Option<DynArray>,
}

/// Finds sorted unique elements (and optionally indices, inverse, counts) of flattened `a`.
pub fn unique(
    a: &DynArray,
    return_index: bool,
    return_inverse: bool,
    return_counts: bool,
) -> Result<UniqueDyn> {
    if a.ndim() == 0 {
        return Err(Error::InvalidValue);
    }
    let orig_shape = a.shape().to_vec();
    let flat = ravel(a, Order::C)?;
    let n = flat.len();
    let dtype = flat.dtype();
    with_real!(
        dtype,
        T => {
            // SAFETY: `flat` is 1-D C-contiguous with `n` initialized elements of `T`.
            let data: &[T] = if n == 0 {
                &[]
            } else {
                unsafe { std::slice::from_raw_parts(flat.as_ptr().cast::<T>(), n) }
            };
            let (values_v, indices_v, inverse_v, counts_v) =
                if !return_index && !return_inverse && !return_counts {
                    let ranks = data.iter().map(|x| x.rank()).collect();
                    (distinct::<T>(ranks), Vec::new(), Vec::new(), Vec::new())
                } else if !return_index && !return_inverse && return_counts {
                    let ranks = data.iter().map(|x| x.rank()).collect();
                    let (v, c) = distinct_counts::<T>(ranks);
                    (v, Vec::new(), Vec::new(), c)
                } else {
                    distinct_all(data)
                };
            let vlen = values_v.len();
            let values = DynArray::from_vec(values_v, &[vlen])?;
            let indices = return_index
                .then(|| pos_vec_to_dyn(indices_v, &[vlen]))
                .transpose()?;
            let inverse = return_inverse
                .then(|| pos_vec_to_dyn(inverse_v, &orig_shape))
                .transpose()?;
            let counts = return_counts
                .then(|| pos_vec_to_dyn(counts_v, &[vlen]))
                .transpose()?;
            Ok(UniqueDyn {
                values,
                indices,
                inverse,
                counts,
            })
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
    fn sort_partition_and_search() {
        let a = arr(vec![3i32, 1, 2, 9, 7, 8], &[2, 3]);
        assert_eq!(
            sort(&a, Some(1), false).unwrap().to_vec::<i32>().unwrap(),
            [1, 2, 3, 7, 8, 9]
        );
        assert_eq!(
            argsort(&a, Some(0)).unwrap().to_vec::<i64>().unwrap(),
            [0, 0, 0, 1, 1, 1]
        );
        let p = partition(&arr(vec![5i32, 1, 4, 2, 3], &[5]), &[2], Some(0)).unwrap();
        assert_eq!(p.to_vec::<i32>().unwrap()[2], 3);
        let ap = argpartition(&arr(vec![5i32, 1, 4, 2, 3], &[5]), &[2], Some(0)).unwrap();
        assert_eq!(ap.to_vec::<i64>().unwrap()[2], 4);

        let ip = arr(vec![3i32, 1, 2], &[3]);
        sort_inplace(&ip, 0, false).unwrap();
        assert_eq!(ip.to_vec::<i32>().unwrap(), [1, 2, 3]);

        let s = searchsorted(
            &arr(vec![10i32, 20, 30], &[3]),
            SearchValue::Int(20),
            Side::Right,
        )
        .unwrap();
        assert_eq!(s.ndim(), 0);
        assert_eq!(s.to_vec::<i64>().unwrap(), [2]);
    }

    #[test]
    fn accumulate_quantiles_and_unique() {
        let a = arr(vec![1i32, 2, 3, 4], &[2, 2]);
        assert_eq!(
            accumulate(&a, None, false)
                .unwrap()
                .to_vec::<i64>()
                .unwrap(),
            [1, 3, 6, 10]
        );
        assert_eq!(
            accumulate(&a, Some(0), true)
                .unwrap()
                .to_vec::<i64>()
                .unwrap(),
            [1, 2, 3, 8]
        );
        let m = median(&arr(vec![7i32, 1, 3, 2], &[4]), None).unwrap();
        assert_eq!(m.to_vec::<f64>().unwrap(), [2.5]);
        let q = quantiles(
            &arr(vec![1.0f64, 2.0, 3.0, 4.0], &[4]),
            &[0.25, 0.75],
            true,
            false,
            None,
        )
        .unwrap();
        assert_eq!(q.to_vec::<f64>().unwrap(), [1.75, 3.25]);

        let u = unique(&arr(vec![5i32, 2, 5, 2], &[2, 2]), true, true, true).unwrap();
        assert_eq!(u.values.to_vec::<i32>().unwrap(), [2, 5]);
        assert_eq!(u.indices.unwrap().to_vec::<i64>().unwrap(), [1, 0]);
        assert_eq!(u.inverse.unwrap().to_vec::<i64>().unwrap(), [1, 0, 1, 0]);
        assert_eq!(u.counts.unwrap().to_vec::<i64>().unwrap(), [2, 2]);
    }
}
