//! Linear algebra and tensor contractions on [`DynArray`]s.

use std::collections::BTreeSet;

use crate::DynArray;
use crate::decompose_dyn::{fits_float, float_result_dtype, load_f64, store_f64};
use crate::dtype::{Casting, can_cast, promote_types};
use crate::dtype::{DType, Item};
use crate::error::{Error, Result};
use crate::kernels::complex::Complex;
use crate::kernels::element::{Element, RawBool};
use crate::kernels::linalg::cross_raw;
use crate::kernels::linalg_extra::{
    EinsumOptimize, EinsumSpec, MatrixNormOrd, cond as cond_f64, eig as eig_f64,
    eigvals as eigvals_f64, kron as kron_t, matrix_norm as matrix_norm_f64,
    matrix_power as matrix_power_t, matrix_power_neg as matrix_power_neg_f64, matvec as matvec_t,
    multi_dot as multi_dot_t, tensordot as tensordot_t, tensorinv as tensorinv_f64,
    tensorsolve as tensorsolve_f64, vecdot as vecdot_t, vecmat as vecmat_t,
    vector_norm as vector_norm_f64,
};
use crate::kernels::manip::diagonal_layout;
use crate::kernels::typed::{Array, View};
use crate::kernels::walk::{axis_order, binary, broadcast_shape, broadcast_strides};
use crate::layout::MAX_NDIM;
use crate::layout::Order;
use crate::reductions::{self, Reduction};

/// Which matrix/vector product [`product`] computes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Product {
    Matmul,
    Dot,
    Inner,
    Vdot,
}

/// An argument that can be a [`DynArray`] or a Python scalar value (NEP 50 weak scalar).
#[derive(Clone, Copy, Debug)]
pub enum DynArg<'a> {
    Array(&'a DynArray),
    Bool(bool),
    Int(i64),
    Float(f64),
}

impl DynArg<'_> {
    fn shape(&self) -> &[usize] {
        match self {
            DynArg::Array(a) => a.shape(),
            _ => &[],
        }
    }

    fn strides(&self) -> &[isize] {
        match self {
            DynArg::Array(a) => a.strides(),
            _ => &[],
        }
    }

    fn is_f_contiguous(&self) -> bool {
        match self {
            DynArg::Array(a) => a.is_f_contiguous(),
            _ => true,
        }
    }
}

macro_rules! with_reduce {
    ($dtype:expr, $t:ident => $body:expr) => {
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
            _ => return Err(Error::InvalidValue),
        }
    };
}

macro_rules! with_number {
    ($dtype:expr, $t:ident => $body:expr) => {
        match $dtype {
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
            _ => return Err(Error::InvalidValue),
        }
    };
}

#[inline]
fn is_real(d: DType) -> bool {
    !matches!(d, DType::C64 | DType::C128 | DType::Opaque { .. })
}

#[inline]
fn is_float(d: DType) -> bool {
    matches!(d, DType::F32 | DType::F64)
}

fn to_float_or_f32(d: DType) -> DType {
    match d {
        DType::Bool | DType::I8 | DType::U8 | DType::I16 | DType::U16 | DType::F32 => DType::F32,
        _ => DType::F64,
    }
}

/// Common dtype for multiplication across `dtypes`, matching `Ufunc::Multiply` / NumPy rules.
pub fn common_multiply_dtype(dtypes: &[DType]) -> Option<DType> {
    if dtypes.is_empty() || dtypes.iter().any(|&d| !is_real(d)) {
        return None;
    }
    if dtypes.iter().any(|&d| is_float(d)) {
        let has_f64 = dtypes.iter().any(|&d| to_float_or_f32(d) == DType::F64);
        return Some(if has_f64 { DType::F64 } else { DType::F32 });
    }
    let mut cur = dtypes[0];
    for &d in &dtypes[1..] {
        cur = promote_types(cur, d).ok()?;
    }
    Some(cur)
}

/// Common dtype across `DynArg`s (strong arrays/bools + weak Python ints/floats).
pub fn common_multiply_args(args: &[DynArg<'_>]) -> Result<DType> {
    let mut strong = Vec::new();
    let mut has_float = false;
    let mut has_int = false;
    for arg in args {
        match *arg {
            DynArg::Array(a) => strong.push(a.dtype()),
            DynArg::Bool(_) => strong.push(DType::Bool),
            DynArg::Int(_) => has_int = true,
            DynArg::Float(_) => has_float = true,
        }
    }
    if strong.is_empty() {
        return Err(Error::InvalidValue);
    }
    let mut dtype = common_multiply_dtype(&strong).ok_or(Error::InvalidValue)?;
    if has_float && !is_float(dtype) {
        dtype = DType::F64;
    } else if has_int && dtype == DType::Bool {
        dtype = DType::I64;
    }
    Ok(dtype)
}

/// Settles a [`DynArg`] into a [`DynArray`] of `target` dtype, enforcing NumPy's scalar fit rules.
fn settle_arg(arg: DynArg<'_>, target: DType) -> Result<DynArray> {
    match arg {
        DynArg::Array(a) => a.astype(target),
        DynArg::Bool(b) => DynArray::from_vec(vec![RawBool::from(b)], &[])?.astype(target),
        DynArg::Float(v) => match target {
            DType::F64 => DynArray::from_vec(vec![v], &[]),
            DType::F32 => {
                let x = v as f32;
                if !(x.is_normal() || x as f64 == v || v.is_nan()) {
                    return Err(Error::InvalidValue);
                }
                DynArray::from_vec(vec![x], &[])
            }
            _ => Err(Error::InvalidValue),
        },
        DynArg::Int(v) => match target {
            DType::F64 => {
                if v.unsigned_abs() > 1 << 53 {
                    return Err(Error::InvalidValue);
                }
                DynArray::from_vec(vec![v as f64], &[])
            }
            DType::F32 => {
                if v.unsigned_abs() > 1 << 53 {
                    return Err(Error::InvalidValue);
                }
                DynArray::from_vec(vec![v as f32], &[])
            }
            DType::I64 => DynArray::from_vec(vec![v], &[]),
            DType::U64 => DynArray::from_vec(
                vec![u64::try_from(v).map_err(|_| Error::InvalidValue)?],
                &[],
            ),
            DType::I32 => DynArray::from_vec(
                vec![i32::try_from(v).map_err(|_| Error::InvalidValue)?],
                &[],
            ),
            DType::U32 => DynArray::from_vec(
                vec![u32::try_from(v).map_err(|_| Error::InvalidValue)?],
                &[],
            ),
            DType::I16 => DynArray::from_vec(
                vec![i16::try_from(v).map_err(|_| Error::InvalidValue)?],
                &[],
            ),
            DType::U16 => DynArray::from_vec(
                vec![u16::try_from(v).map_err(|_| Error::InvalidValue)?],
                &[],
            ),
            DType::I8 => {
                DynArray::from_vec(vec![i8::try_from(v).map_err(|_| Error::InvalidValue)?], &[])
            }
            DType::U8 => {
                DynArray::from_vec(vec![u8::try_from(v).map_err(|_| Error::InvalidValue)?], &[])
            }
            _ => Err(Error::InvalidValue),
        },
    }
}

#[inline]
fn dyn_as_view<T: Item>(a: &DynArray) -> Result<View<'_, T>> {
    let (ptr, strides) = a.as_raw::<T>().ok_or(Error::InvalidValue)?;
    // SAFETY: `DynArray` checked bounds and alignment for `shape` and `strides`.
    unsafe { View::from_raw_parts(ptr, a.shape(), &strides[..a.ndim()]) }
}

#[inline]
fn array_into_dyn<T: Item>(arr: Array<T>) -> Result<DynArray> {
    let shape = arr.shape().to_vec();
    DynArray::from_vec(arr.into_vec(), &shape)
}

#[inline]
fn resolve_axis(axis: isize, ndim: usize) -> Result<usize> {
    let i = if axis < 0 { axis + ndim as isize } else { axis };
    usize::try_from(i)
        .ok()
        .filter(|&i| i < ndim)
        .ok_or(Error::AxisOutOfRange {
            axis: axis.unsigned_abs(),
            ndim,
        })
}

fn is_c_axis_order(shape: &[usize], strides: &[&[isize]]) -> bool {
    let ndim = shape.len();
    if ndim <= 1 {
        return true;
    }
    let order = axis_order(ndim, strides);
    order[..ndim].iter().filter(|&&i| shape[i] != 1).is_sorted()
}

/// Copies a C-contiguous [`DynArray`] `src` into a writable C-contiguous `dst` of the same shape
/// and dtype.
pub fn copy_into(dst: &DynArray, src: &DynArray) -> Result<()> {
    if !dst.is_writeable()
        || !dst.is_c_contiguous()
        || !src.is_c_contiguous()
        || dst.dtype() != src.dtype()
        || dst.shape() != src.shape()
    {
        return Err(Error::InvalidValue);
    }
    let bytes = src.len() * src.dtype().size();
    if bytes > 0 {
        // SAFETY: `src` is a fresh array or disjoint C-contiguous buffer; both pointers are valid
        // for `bytes`.
        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), dst.as_ptr(), bytes) };
    }
    Ok(())
}

/// Matrix / vector product (`matmul`, `dot`, `inner`, `vdot`) on two non-scalar [`DynArray`]s.
pub fn product(what: Product, a: &DynArray, b: &DynArray) -> Result<DynArray> {
    if a.ndim() == 0 || b.ndim() == 0 {
        return Err(Error::ShapeMismatch);
    }
    let most = match what {
        Product::Matmul => MAX_NDIM,
        Product::Dot | Product::Inner => 2,
        Product::Vdot => 1,
    };
    if a.ndim().max(b.ndim()) > most {
        return Err(Error::ShapeMismatch);
    }
    let run = common_multiply_dtype(&[a.dtype(), b.dtype()]).ok_or(Error::InvalidValue)?;

    let (outer_a, outer_b) = (a.ndim().saturating_sub(2), b.ndim().saturating_sub(2));
    let (mut shape, stack) = broadcast_shape(&a.shape()[..outer_a], &b.shape()[..outer_b])?;
    let sa_b = broadcast_strides(
        &a.shape()[..outer_a],
        &a.strides()[..outer_a],
        &shape[..stack],
    )?;
    let sb_b = broadcast_strides(
        &b.shape()[..outer_b],
        &b.strides()[..outer_b],
        &shape[..stack],
    )?;
    if !is_c_axis_order(&shape[..stack], &[&sa_b[..stack], &sb_b[..stack]]) {
        return Err(Error::InvalidValue);
    }

    let a_buf;
    let a = if a.dtype() != run {
        a_buf = a.astype(run)?;
        &a_buf
    } else {
        a
    };
    let b_buf;
    let b = if b.dtype() != run {
        b_buf = b.astype(run)?;
        &b_buf
    } else {
        b
    };
    let core = |x: &DynArray| {
        let es = x.element_strides();
        match x.ndim() {
            1 => ([1, x.shape()[0]], [0, es[0]]),
            n => ([x.shape()[n - 2], x.shape()[n - 1]], [es[n - 2], es[n - 1]]),
        }
    };
    let (([m, k], sa_core), ([l, n], sb_core)) = (core(a), core(b));
    let ([l, n], sb_core) = if b.ndim() == 1 || what == Product::Inner {
        ([n, l], [sb_core[1], sb_core[0]])
    } else {
        ([l, n], sb_core)
    };
    if k != l {
        return Err(Error::ShapeMismatch);
    }

    let sa_b = broadcast_strides(
        &a.shape()[..outer_a],
        &a.element_strides()[..outer_a],
        &shape[..stack],
    )?;
    let sb_b = broadcast_strides(
        &b.shape()[..outer_b],
        &b.element_strides()[..outer_b],
        &shape[..stack],
    )?;
    let mut sa = [0isize; MAX_NDIM];
    let mut sb = [0isize; MAX_NDIM];
    sa[..stack].copy_from_slice(&sa_b[..stack]);
    sa[stack..stack + 2].copy_from_slice(&sa_core);
    sb[..stack].copy_from_slice(&sb_b[..stack]);
    sb[stack..stack + 2].copy_from_slice(&sb_core);

    let mut ndim = stack;
    for &(len, src_ndim) in &[(m, a.ndim()), (n, b.ndim())] {
        if src_ndim > 1 {
            if ndim >= MAX_NDIM {
                return Err(Error::TooManyDims(ndim + 1));
            }
            shape[ndim] = len;
            ndim += 1;
        }
    }

    let out = DynArray::zeros(run, &shape[..ndim], Order::C)?;
    let mut so = [0isize; MAX_NDIM];
    so[stack] = n as isize;
    so[stack + 1] = 1;
    let mut step = (m * n) as isize;
    for (idx, &dim) in shape[..stack].iter().enumerate().rev() {
        so[idx] = step;
        step *= dim as isize;
    }

    with_reduce!(run, T => unsafe {
        crate::kernels::linalg::matmul_raw::<T>(
            &shape[..stack],
            [m, k, n],
            (a.as_ptr().cast(), &sa[..stack + 2]),
            (b.as_ptr().cast(), &sb[..stack + 2]),
            (out.as_ptr().cast(), &so[..stack + 2]),
        );
    });
    Ok(out)
}

/// Outer product of two 1-D [`DynArray`]s.
pub fn outer(a: &DynArray, b: &DynArray) -> Result<DynArray> {
    if a.ndim() != 1 || b.ndim() != 1 {
        return Err(Error::ShapeMismatch);
    }
    let run = common_multiply_dtype(&[a.dtype(), b.dtype()]).ok_or(Error::InvalidValue)?;
    let a = a.astype(run)?;
    let b = b.astype(run)?;
    let shape = [a.shape()[0], b.shape()[0]];
    let out = DynArray::zeros(run, &shape, Order::C)?;
    let sa = a.element_strides()[0];
    let sb = b.element_strides()[0];
    with_reduce!(run, T => unsafe {
        binary::<T, T, T>(
            &shape,
            (a.as_ptr().cast(), &[sa, 0]),
            (b.as_ptr().cast(), &[0, sb]),
            (out.as_ptr().cast(), &[shape[1] as isize, 1]),
            Element::multiply,
        );
    });
    Ok(out)
}

/// Cross product of vectors of length 3 along `axis` with broadcasting over remaining axes.
pub fn cross(a: &DynArray, b: &DynArray, axis: isize) -> Result<DynArray> {
    if a.ndim() == 0 || b.ndim() == 0 {
        return Err(Error::ShapeMismatch);
    }
    let ax_a = resolve_axis(axis, a.ndim())?;
    let ax_b = resolve_axis(axis, b.ndim())?;
    if a.shape()[ax_a] != 3 || b.shape()[ax_b] != 3 {
        return Err(Error::ShapeMismatch);
    }
    let run = common_multiply_dtype(&[a.dtype(), b.dtype()]).ok_or(Error::InvalidValue)?;
    if run == DType::Bool {
        return Err(Error::InvalidValue);
    }
    let a = a.astype(run)?;
    let b = b.astype(run)?;

    let move_last = |x: &DynArray, ax: usize| -> Result<DynArray> {
        let mut perm: Vec<usize> = (0..x.ndim()).filter(|&i| i != ax).collect();
        perm.push(ax);
        x.permute(&perm)
    };
    let a_m = move_last(&a, ax_a)?;
    let b_m = move_last(&b, ax_b)?;
    let (shape_buf, ndim) = broadcast_shape(a_m.shape(), b_m.shape())?;
    let moved_shape = &shape_buf[..ndim];
    let bcast_a = broadcast_strides(a_m.shape(), &a_m.element_strides()[..ndim], moved_shape)?;
    let bcast_b = broadcast_strides(b_m.shape(), &b_m.element_strides()[..ndim], moved_shape)?;

    let out_ax = resolve_axis(axis, ndim)?;
    let mut final_shape = moved_shape[..ndim - 1].to_vec();
    final_shape.insert(out_ax, 3);
    let out = DynArray::zeros(run, &final_shape, Order::C)?;
    let so = out.element_strides();
    let mut so_moved: Vec<isize> = (0..ndim).filter(|&i| i != out_ax).map(|i| so[i]).collect();
    so_moved.push(so[out_ax]);

    with_number!(run, T => unsafe {
        cross_raw::<T>(
            &moved_shape[..ndim - 1],
            (a_m.as_ptr().cast(), &bcast_a[..ndim]),
            (b_m.as_ptr().cast(), &bcast_b[..ndim]),
            (out.as_ptr().cast(), &so_moved),
        );
    });
    Ok(out)
}

/// Kronecker product of two arrays/scalars.
pub fn kron(a: DynArg<'_>, b: DynArg<'_>) -> Result<DynArray> {
    if a.shape().len().max(b.shape().len()) > MAX_NDIM {
        return Err(Error::TooManyDims(MAX_NDIM + 1));
    }
    let run = common_multiply_args(&[a, b])?;
    let a = settle_arg(a, run)?;
    let b = settle_arg(b, run)?;
    with_reduce!(run, T => {
        let va = dyn_as_view::<T>(&a)?;
        let vb = dyn_as_view::<T>(&b)?;
        array_into_dyn(kron_t(&va, &vb)?)
    })
}

/// Tensor dot product along explicit axis lists `axes_a` and `axes_b`.
pub fn tensordot(
    a: &DynArray,
    b: &DynArray,
    axes_a: &[usize],
    axes_b: &[usize],
) -> Result<DynArray> {
    let run = common_multiply_dtype(&[a.dtype(), b.dtype()]).ok_or(Error::InvalidValue)?;
    let a = a.astype(run)?;
    let b = b.astype(run)?;
    with_reduce!(run, T => {
        let va = dyn_as_view::<T>(&a)?;
        let vb = dyn_as_view::<T>(&b)?;
        array_into_dyn(tensordot_t(&va, &vb, axes_a, axes_b)?)
    })
}

/// Vector dot product along `axis` with broadcasting over remaining dimensions.
pub fn vecdot(a: &DynArray, b: &DynArray, axis: isize) -> Result<DynArray> {
    if a.ndim() == 0 || b.ndim() == 0 {
        return Err(Error::ShapeMismatch);
    }
    let run = common_multiply_dtype(&[a.dtype(), b.dtype()]).ok_or(Error::InvalidValue)?;
    let a = a.astype(run)?;
    let b = b.astype(run)?;
    with_reduce!(run, T => {
        let va = dyn_as_view::<T>(&a)?;
        let vb = dyn_as_view::<T>(&b)?;
        array_into_dyn(vecdot_t(&va, &vb, axis)?)
    })
}

/// Matrix-vector product `(..., m, n) @ (..., n) -> (..., m)`.
pub fn matvec(a: &DynArray, b: &DynArray) -> Result<DynArray> {
    if a.ndim() < 2 || b.ndim() < 1 {
        return Err(Error::ShapeMismatch);
    }
    let run = common_multiply_dtype(&[a.dtype(), b.dtype()]).ok_or(Error::InvalidValue)?;
    let a = a.astype(run)?;
    let b = b.astype(run)?;
    with_reduce!(run, T => {
        let va = dyn_as_view::<T>(&a)?;
        let vb = dyn_as_view::<T>(&b)?;
        array_into_dyn(matvec_t(&va, &vb)?)
    })
}

/// Vector-matrix product `(..., n) @ (..., n, m) -> (..., m)`.
pub fn vecmat(a: &DynArray, b: &DynArray) -> Result<DynArray> {
    if a.ndim() < 1 || b.ndim() < 2 {
        return Err(Error::ShapeMismatch);
    }
    let run = common_multiply_dtype(&[a.dtype(), b.dtype()]).ok_or(Error::InvalidValue)?;
    let a = a.astype(run)?;
    let b = b.astype(run)?;
    with_reduce!(run, T => {
        let va = dyn_as_view::<T>(&a)?;
        let vb = dyn_as_view::<T>(&b)?;
        array_into_dyn(vecmat_t(&va, &vb)?)
    })
}

/// NumPy's order `'K'` for `einsum` output: axis order that walks the given operands best.
fn einsum_keep_order(spec: &EinsumSpec, ops: &[DynArg<'_>]) -> Vec<usize> {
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
            for ((l, &n), &stride) in input.iter().zip(op.shape()).zip(op.strides()) {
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

fn lay_out_array<T: Item>(arr: Array<T>, axes: &[usize]) -> Result<DynArray> {
    let n_out = arr.shape().len();
    if axes.is_sorted() || n_out <= 1 {
        return array_into_dyn(arr);
    }
    let laid = arr.view().permute(axes)?.to_array();
    let laid_dyn = array_into_dyn(laid)?;
    let mut back = [0usize; MAX_NDIM];
    for (i, &axis) in axes.iter().enumerate() {
        back[axis] = i;
    }
    laid_dyn.permute(&back[..n_out])
}

/// Evaluates an Einstein summation over `operands` on [`DynArray`]s / Python scalars.
pub fn einsum(
    spec: &EinsumSpec,
    operands: &[DynArg<'_>],
    optimize: EinsumOptimize,
    order: u8,
    dtype_override: Option<DType>,
    casting: Casting,
) -> Result<DynArray> {
    let n_out = spec.output.len();
    if n_out > MAX_NDIM {
        return Err(Error::TooManyDims(n_out));
    }
    // Determine output memory layout from the *given* operands before any conversion.
    let axes: Vec<usize> = match order {
        b'K' => einsum_keep_order(spec, operands),
        b'C' => (0..n_out).collect(),
        b'A' if !operands.iter().all(|o| o.is_f_contiguous()) => (0..n_out).collect(),
        b'A' | b'F' => (0..n_out).rev().collect(),
        _ => return Err(Error::InvalidValue),
    };
    let common_dtype = common_multiply_args(operands)?;
    let target_dtype = match dtype_override {
        Some(dt) => {
            if !is_real(dt) || !can_cast(common_dtype, dt, casting) {
                return Err(Error::InvalidValue);
            }
            dt
        }
        None => common_dtype,
    };
    let settled: Vec<DynArray> = operands
        .iter()
        .map(|&arg| settle_arg(arg, target_dtype))
        .collect::<Result<_>>()?;
    with_reduce!(target_dtype, T => {
        let views: Vec<View<'_, T>> = settled
            .iter()
            .map(dyn_as_view::<T>)
            .collect::<Result<_>>()?;
        let arr = crate::kernels::linalg_extra::einsum(spec, &views, optimize)?;
        lay_out_array(arr, &axes)
    })
}

/// Condition number of a matrix (or stack of matrices).
pub fn cond(x: &DynArray, p: Option<MatrixNormOrd>) -> Result<DynArray> {
    let out_dtype = float_result_dtype(&[x]);
    let arr = load_f64(x, &[], true)?;
    if arr.shape().len() < 2 {
        return Err(Error::ShapeMismatch);
    }
    let out = cond_f64(&arr.view(), p)?;
    store_f64(out, out_dtype, true)
}

/// Read-only view of the diagonal along `(ax1, ax2)` with `offset`.
pub fn diagonal(a: &DynArray, offset: isize, ax1: isize, ax2: isize) -> Result<DynArray> {
    let ndim = a.ndim();
    let ax1 = resolve_axis(ax1, ndim)?;
    let ax2 = resolve_axis(ax2, ndim)?;
    let (nshape, nstrides, byte_off) =
        diagonal_layout(a.shape(), a.strides(), offset, ax1, ax2).ok_or(Error::ShapeMismatch)?;
    let mut view = a.view(byte_off, &nshape, &nstrides)?;
    view.set_read_only();
    Ok(view)
}

fn store_complex(re: Array<f64>, im: Array<f64>, real_dtype: DType) -> Result<DynArray> {
    if !fits_float(real_dtype, re.as_slice(), false)
        || !fits_float(real_dtype, im.as_slice(), false)
    {
        return Err(Error::InvalidValue);
    }
    let shape = re.shape().to_vec();
    match real_dtype {
        DType::F32 => {
            let data: Vec<Complex<f32>> = re
                .into_vec()
                .into_iter()
                .zip(im.into_vec())
                .map(|(r, i)| Complex::new(r as f32, i as f32))
                .collect();
            DynArray::from_vec(data, &shape)
        }
        _ => {
            let data: Vec<Complex<f64>> = re
                .into_vec()
                .into_iter()
                .zip(im.into_vec())
                .map(|(r, i)| Complex::new(r, i))
                .collect();
            DynArray::from_vec(data, &shape)
        }
    }
}

/// Eigenvalues and right eigenvectors `(values, vectors)` as `C64` or `C128` [`DynArray`]s.
pub fn eig(a: &DynArray) -> Result<(DynArray, DynArray)> {
    let real_dtype = float_result_dtype(&[a]);
    let arr = load_f64(a, &[], true)?;
    if arr.shape().len() < 2 {
        return Err(Error::ShapeMismatch);
    }
    let res = eig_f64(&arr.view())?;
    Ok((
        store_complex(res.values_re, res.values_im, real_dtype)?,
        store_complex(res.vectors_re, res.vectors_im, real_dtype)?,
    ))
}

/// Eigenvalues of a square matrix (or stack) as a `C64` or `C128` [`DynArray`].
pub fn eigvals(a: &DynArray) -> Result<DynArray> {
    let real_dtype = float_result_dtype(&[a]);
    let arr = load_f64(a, &[], true)?;
    if arr.shape().len() < 2 {
        return Err(Error::ShapeMismatch);
    }
    let res = eigvals_f64(&arr.view())?;
    store_complex(res.re, res.im, real_dtype)
}

/// Matrix norm over the last two axes.
pub fn matrix_norm(x: &DynArray, ord: MatrixNormOrd, keepdims: bool) -> Result<DynArray> {
    let out_dtype = float_result_dtype(&[x]);
    let arr = load_f64(x, &[], true)?;
    if arr.shape().len() < 2 {
        return Err(Error::ShapeMismatch);
    }
    let mut out = matrix_norm_f64(&arr.view(), ord)?;
    if keepdims {
        let mut sh = out.shape().to_vec();
        sh.extend([1, 1]);
        out = out.reshape(&sh)?;
    }
    store_f64(out, out_dtype, false)
}

/// Matrix power `a ** n` for integer `n`.
pub fn matrix_power(a: &DynArray, n: i64) -> Result<DynArray> {
    let nd = a.ndim();
    if nd < 2 || a.shape()[nd - 2] != a.shape()[nd - 1] {
        return Err(Error::ShapeMismatch);
    }
    if n < 0 {
        let out_dtype = float_result_dtype(&[a]);
        let arr = load_f64(a, &[], true)?;
        let res = matrix_power_neg_f64(&arr.view(), n)?;
        return store_f64(res, out_dtype, false);
    }
    let dtype = a.dtype();
    with_reduce!(dtype, T => {
        let va = dyn_as_view::<T>(a)?;
        array_into_dyn(matrix_power_t(&va, n as u64)?)
    })
}

/// Transposes the last two axes of `x` without copying.
pub fn matrix_transpose(x: &DynArray) -> Result<DynArray> {
    let nd = x.ndim();
    if nd < 2 {
        return Err(Error::ShapeMismatch);
    }
    let mut perm: Vec<usize> = (0..nd).collect();
    perm.swap(nd - 2, nd - 1);
    x.permute(&perm)
}

/// Optimal-parenthesization matrix chain product of 2 or more 1-D/2-D [`DynArray`]s.
pub fn multi_dot(arrays: &[&DynArray]) -> Result<DynArray> {
    if arrays.len() < 2 || arrays.iter().any(|a| a.ndim() == 0 || a.ndim() > 2) {
        return Err(Error::ShapeMismatch);
    }
    let dtypes: Vec<DType> = arrays.iter().map(|a| a.dtype()).collect();
    let run = common_multiply_dtype(&dtypes).ok_or(Error::InvalidValue)?;
    let converted: Vec<DynArray> = arrays
        .iter()
        .map(|a| a.astype(run))
        .collect::<Result<_>>()?;
    with_reduce!(run, T => {
        let views: Vec<View<'_, T>> = converted
            .iter()
            .map(dyn_as_view::<T>)
            .collect::<Result<_>>()?;
        array_into_dyn(multi_dot_t(&views)?)
    })
}

/// Tensor inverse across the first `ind` axes (`ind > 0`).
pub fn tensorinv(a: &DynArray, ind: usize) -> Result<DynArray> {
    let out_dtype = float_result_dtype(&[a]);
    if ind == 0 || ind > a.ndim() || a.shape().contains(&0) {
        return Err(Error::ShapeMismatch);
    }
    let arr = load_f64(a, &[], false)?;
    let res = tensorinv_f64(&arr.view(), ind)?;
    store_f64(res, out_dtype, false)
}

/// Solves tensor equation `a x = b`.
pub fn tensorsolve(a: &DynArray, b: &DynArray, axes: Option<&[isize]>) -> Result<DynArray> {
    let out_dtype = float_result_dtype(&[a, b]);
    let a64 = load_f64(a, &[], false)?;
    if a64.shape().is_empty() {
        return Err(Error::ShapeMismatch);
    }
    let b64 = load_f64(b, &[], false)?;
    let res = tensorsolve_f64(&a64.view(), &b64.view(), axes)?;
    store_f64(res, out_dtype, false)
}

/// Sum along diagonals of `a` over `(ax1, ax2)` with `offset`.
pub fn trace(
    a: &DynArray,
    offset: isize,
    ax1: isize,
    ax2: isize,
    dtype: Option<DType>,
) -> Result<DynArray> {
    let ndim = a.ndim();
    let ax1 = resolve_axis(ax1, ndim)?;
    let ax2 = resolve_axis(ax2, ndim)?;
    let (d_shape, d_strides, byte_off) =
        diagonal_layout(a.shape(), a.strides(), offset, ax1, ax2).ok_or(Error::ShapeMismatch)?;
    let default_dtype =
        reductions::result_dtype(Reduction::Sum, a.dtype()).ok_or(Error::InvalidValue)?;
    let out_dtype = dtype.unwrap_or(default_dtype);
    if !is_real(out_dtype) {
        return Err(Error::InvalidValue);
    }
    let diag = a.view(byte_off, &d_shape, &d_strides)?;
    let axis = [d_shape.len() - 1];
    let res = if is_float(out_dtype) {
        let casted = diag.astype(out_dtype)?;
        reductions::reduce(&casted, Reduction::Sum, Some(&axis), false, 0)?
    } else {
        let unsigned_acc =
            matches!(
                a.dtype(),
                DType::Bool | DType::U8 | DType::U16 | DType::U32 | DType::U64
            ) && !matches!(out_dtype, DType::I8 | DType::I16 | DType::I32 | DType::I64);
        let acc = if unsigned_acc { DType::U64 } else { DType::I64 };
        let casted = if a.dtype() == acc
            || (acc == DType::I64
                && !is_float(a.dtype())
                && !matches!(a.dtype(), DType::U8 | DType::U16 | DType::U32 | DType::U64))
            || (acc == DType::U64
                && matches!(a.dtype(), DType::U8 | DType::U16 | DType::U32 | DType::U64))
        {
            diag
        } else {
            diag.astype(acc)?
        };
        let summed = reductions::reduce(&casted, Reduction::Sum, Some(&axis), false, 0)?;
        summed.astype(out_dtype)?
    };
    Ok(if res.is_c_contiguous() {
        res
    } else {
        res.copy(Order::C)
    })
}

/// Vector norm over `axes` (unique indices in `0..ndim`).
pub fn vector_norm(x: &DynArray, axes: &[usize], keepdims: bool, ord: f64) -> Result<DynArray> {
    if ord.is_nan() {
        return Err(Error::InvalidValue);
    }
    let out_dtype = float_result_dtype(&[x]);
    let ndim = x.ndim();
    let arr = load_f64(x, &[], true)?;
    let mut out = vector_norm_f64(&arr.view(), axes, ord)?;
    if keepdims {
        let mut kshape = vec![0usize; ndim];
        let mut reduced = vec![false; ndim];
        for &ax in axes {
            if ax >= ndim {
                return Err(Error::AxisOutOfRange { axis: ax, ndim });
            }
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
        out = out.reshape(&kshape)?;
    }
    store_f64(out, out_dtype, false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::linalg_extra::parse_subscripts;

    #[test]
    fn product_outer_cross_on_dyn_array() {
        let a = DynArray::from_vec(vec![1i32, 2, 3, 4], &[2, 2]).unwrap();
        let b = DynArray::from_vec(vec![5.0f32, 6.0], &[2]).unwrap();
        let m = product(Product::Matmul, &a, &b).unwrap();
        assert_eq!(m.dtype(), DType::F64);
        assert_eq!(m.to_vec::<f64>().unwrap(), [17.0, 39.0]);

        let v1 = DynArray::from_vec(vec![1i64, 2, 3], &[3]).unwrap();
        let v2 = DynArray::from_vec(vec![4i64, 5, 6], &[3]).unwrap();
        let d = product(Product::Dot, &v1, &v2).unwrap();
        assert_eq!(d.ndim(), 0);
        assert_eq!(d.to_vec::<i64>().unwrap(), [32]);

        let o = outer(&v1, &v2).unwrap();
        assert_eq!(o.shape(), &[3, 3]);
        assert_eq!(o.to_vec::<i64>().unwrap(), [4, 5, 6, 8, 10, 12, 12, 15, 18]);

        let x = DynArray::from_vec(vec![1i32, 0, 0], &[3]).unwrap();
        let y = DynArray::from_vec(vec![0i32, 1, 0], &[3]).unwrap();
        let c = cross(&x, &y, -1).unwrap();
        assert_eq!(c.to_vec::<i32>().unwrap(), [0, 0, 1]);
    }

    #[test]
    fn kron_tensordot_vecdot_matvec_vecmat() {
        let a = DynArray::from_vec(vec![1i64, 2, 3, 4], &[2, 2]).unwrap();
        let b = DynArray::from_vec(vec![0i64, 5, 6, 7], &[2, 2]).unwrap();
        let k = kron(DynArg::Array(&a), DynArg::Array(&b)).unwrap();
        assert_eq!(k.shape(), &[4, 4]);
        assert_eq!(k.to_vec::<i64>().unwrap()[0..4], [0, 5, 0, 10]);

        let ks = kron(DynArg::Int(3), DynArg::Array(&a)).unwrap();
        assert_eq!(ks.to_vec::<i64>().unwrap(), [3, 6, 9, 12]);

        let td = tensordot(&a, &b, &[1], &[0]).unwrap();
        assert_eq!(td.to_vec::<i64>().unwrap(), [12, 19, 24, 43]);

        let v = DynArray::from_vec(vec![1.0f32, 2.0], &[2]).unwrap();
        let mv = matvec(&a.astype(DType::F32).unwrap(), &v).unwrap();
        assert_eq!(mv.dtype(), DType::F32);
        assert_eq!(mv.to_vec::<f32>().unwrap(), [5.0, 11.0]);

        let vm = vecmat(&v, &a.astype(DType::F32).unwrap()).unwrap();
        assert_eq!(vm.to_vec::<f32>().unwrap(), [7.0, 10.0]);

        let vd = vecdot(&v, &v, -1).unwrap();
        assert_eq!(vd.ndim(), 0);
        assert_eq!(vd.to_vec::<f32>().unwrap(), [5.0]);
    }

    #[test]
    fn einsum_and_layout() {
        let f = DynArray::zeros(DType::F64, &[2, 3, 5], Order::F).unwrap();
        let g = DynArray::zeros(DType::F64, &[4, 3], Order::F).unwrap();
        let spec = parse_subscripts("...ft,mf->...mt", &[f.shape(), g.shape()]).unwrap();
        let res_k = einsum(
            &spec,
            &[DynArg::Array(&f), DynArg::Array(&g)],
            EinsumOptimize::Greedy,
            b'K',
            None,
            Casting::Safe,
        )
        .unwrap();
        assert_eq!(res_k.shape(), &[2, 4, 5]);
        assert_eq!(res_k.strides(), &[32, 8, 64]);

        let res_f = einsum(
            &spec,
            &[DynArg::Array(&f), DynArg::Array(&g)],
            EinsumOptimize::Greedy,
            b'F',
            None,
            Casting::Safe,
        )
        .unwrap();
        assert_eq!(res_f.shape(), &[2, 4, 5]);
        assert!(res_f.is_f_contiguous());
    }

    #[test]
    fn eig_norms_power_trace_diagonal_tensors() {
        let m = DynArray::from_vec(vec![2.0f32, 1.0, 1.0, 3.0], &[2, 2]).unwrap();
        let c = cond(&m, None).unwrap();
        assert_eq!(c.dtype(), DType::F32);

        let ev = eigvals(&m).unwrap();
        assert_eq!(ev.dtype(), DType::C64);
        assert_eq!(ev.shape(), &[2]);

        let (vals, vecs) = eig(&m).unwrap();
        assert_eq!((vals.dtype(), vecs.dtype()), (DType::C64, DType::C64));

        let d = diagonal(&m, 0, -2, -1).unwrap();
        assert!(!d.is_writeable());
        assert_eq!(d.to_vec::<f32>().unwrap(), [2.0, 3.0]);

        let tr = trace(&m, 0, -2, -1, None).unwrap();
        assert_eq!(tr.dtype(), DType::F32);
        assert_eq!(tr.to_vec::<f32>().unwrap(), [5.0]);

        let mn = matrix_norm(&m, MatrixNormOrd::Fro, true).unwrap();
        assert_eq!(mn.shape(), &[1, 1]);
        assert_eq!(mn.dtype(), DType::F32);

        let vn = vector_norm(&m, &[0, 1], false, 2.0).unwrap();
        assert_eq!(vn.ndim(), 0);

        let mp = matrix_power(&m, -1).unwrap();
        assert_eq!(mp.dtype(), DType::F32);

        let mt = matrix_transpose(&m).unwrap();
        assert_eq!(mt.to_vec::<f32>().unwrap(), [2.0, 1.0, 1.0, 3.0]);

        let md = multi_dot(&[&m, &m]).unwrap();
        assert_eq!(md.to_vec::<f32>().unwrap(), [5.0, 5.0, 5.0, 10.0]);

        let eye4 = DynArray::from_vec(
            vec![
                1.0f64, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
            ],
            &[2, 2, 2, 2],
        )
        .unwrap();
        let ti = tensorinv(&eye4, 2).unwrap();
        assert_eq!(ti.shape(), &[2, 2, 2, 2]);
        let rhs = DynArray::from_vec(vec![1.0f64, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
        let ts = tensorsolve(&eye4, &rhs, None).unwrap();
        assert_eq!(ts.to_vec::<f64>().unwrap(), [1.0, 2.0, 3.0, 4.0]);
    }
}
