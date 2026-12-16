//! Linear algebra, tensor contractions, norms, and matrix decompositions on [`Array`]s.
//!
//! Supports all numeric [`DType`]s including `C64`/`C128` via `faer`, with arbitrary N-D
//! batching up to [`MAX_NDIM`] (64D).

use std::collections::BTreeSet;
use std::mem::size_of;

use faer::linalg::solvers::{DenseSolveCore, Solve};
use faer::{Accum, Mat, Side, c64, get_global_parallelism};

use crate::complex::Complex;
use crate::kernels::element::{Cast, Element, RawBool};
use crate::kernels::linalg::{cross_raw, matmul_raw};
use crate::kernels::linalg_extra::einsum_path as kernel_einsum_path;
pub use crate::kernels::linalg_extra::{
    EinsumOptimize, EinsumPath, EinsumSpec, MatrixNormOrd, parse_subscripts,
};
use crate::kernels::manip::diagonal_layout;
use crate::kernels::par;
use crate::{
    Array, Casting, CopyOrder, DType, Dims, Error, INTP, Item, MAX_NDIM, Order, Result, Scalar,
    axis_order, broadcast_shapes, can_cast, normalize_axes, promote_types, resolve_axis,
};

/// Which matrix/vector product [`product`] computes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Product {
    Matmul,
    Dot,
    Inner,
    Vdot,
}

/// Norm order accepted by [`norm`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum NormOrd {
    Fro,
    Nuc,
    P(f64),
}

impl From<MatrixNormOrd> for NormOrd {
    fn from(ord: MatrixNormOrd) -> Self {
        match ord {
            MatrixNormOrd::Fro => NormOrd::Fro,
            MatrixNormOrd::Nuc => NormOrd::Nuc,
            MatrixNormOrd::P1 => NormOrd::P(1.0),
            MatrixNormOrd::Neg1 => NormOrd::P(-1.0),
            MatrixNormOrd::P2 => NormOrd::P(2.0),
            MatrixNormOrd::Neg2 => NormOrd::P(-2.0),
            MatrixNormOrd::Inf => NormOrd::P(f64::INFINITY),
            MatrixNormOrd::NegInf => NormOrd::P(f64::NEG_INFINITY),
        }
    }
}

impl From<f64> for NormOrd {
    fn from(p: f64) -> Self {
        NormOrd::P(p)
    }
}

/// Least-squares fit returned by [`lstsq`].
#[derive(Clone, Debug)]
pub struct Lstsq {
    pub x: Array,
    pub residuals: Array,
    pub rank: usize,
    pub s: Array,
}

/// Eigenvalues and right eigenvectors returned by [`eig`].
#[derive(Clone, Debug)]
pub struct Eig {
    pub eigenvalues: Array,
    pub eigenvectors: Array,
}

/// Eigenvalues returned by [`eigvals`].
pub type EigVals = Array;

// ============================================================================
// Type Promotion & Casting Helpers (zero `crate::ufunc` / `kernels::typed`)
// ============================================================================

fn ensure_numeric(d: DType) -> Result<()> {
    if d.is_opaque() {
        Err(Error::InvalidValue)
    } else {
        Ok(())
    }
}

/// Common promoted dtype across numeric `dtypes` using `promote_types`.
fn common_product_dtype(dtypes: &[DType]) -> Result<DType> {
    let Some((&first, rest)) = dtypes.split_first() else {
        return Err(Error::Empty);
    };
    ensure_numeric(first)?;
    let mut cur = first;
    for &d in rest {
        ensure_numeric(d)?;
        cur = promote_types(cur, d)?;
    }
    Ok(cur)
}

/// Returns `(work_dtype, real_dtype)` for floating-point linear algebra.
/// Single precision (`F32`/`C64`) is preserved when all inputs are `F32`/`C64`.
fn linalg_float_dtype(inputs: &[&Array]) -> Result<(DType, DType)> {
    if inputs.is_empty() {
        return Err(Error::Empty);
    }
    for a in inputs {
        ensure_numeric(a.dtype())?;
    }
    let is_complex = inputs.iter().any(|a| a.dtype().is_complex());
    let is_single = inputs
        .iter()
        .all(|a| matches!(a.dtype(), DType::F32 | DType::C64));
    Ok(match (is_complex, is_single) {
        (true, true) => (DType::C64, DType::F32),
        (true, false) => (DType::C128, DType::F64),
        (false, true) => (DType::F32, DType::F32),
        (false, false) => (DType::F64, DType::F64),
    })
}

fn cast_array(a: &Array, target: DType) -> Result<Array> {
    let src = a.dtype();
    ensure_numeric(src)?;
    ensure_numeric(target)?;
    if src == target {
        return Ok(a.clone());
    }
    if src.is_complex() && !target.is_complex() {
        return Err(Error::CastError {
            from: src,
            to: target,
        });
    }
    macro_rules! map_from {
        ($src_ty:ty) => {
            match target {
                DType::Bool => a.map_unary(|x: $src_ty| Cast::<RawBool>::cast(x)),
                DType::I8 => a.map_unary(|x: $src_ty| Cast::<i8>::cast(x)),
                DType::U8 => a.map_unary(|x: $src_ty| Cast::<u8>::cast(x)),
                DType::I16 => a.map_unary(|x: $src_ty| Cast::<i16>::cast(x)),
                DType::U16 => a.map_unary(|x: $src_ty| Cast::<u16>::cast(x)),
                DType::I32 => a.map_unary(|x: $src_ty| Cast::<i32>::cast(x)),
                DType::U32 => a.map_unary(|x: $src_ty| Cast::<u32>::cast(x)),
                DType::I64 => a.map_unary(|x: $src_ty| Cast::<i64>::cast(x)),
                DType::U64 => a.map_unary(|x: $src_ty| Cast::<u64>::cast(x)),
                DType::F32 => a.map_unary(|x: $src_ty| Cast::<f32>::cast(x)),
                DType::F64 => a.map_unary(|x: $src_ty| Cast::<f64>::cast(x)),
                DType::C64 => a.map_unary(|x: $src_ty| Complex::new(Cast::<f32>::cast(x), 0.0)),
                DType::C128 => a.map_unary(|x: $src_ty| Complex::new(Cast::<f64>::cast(x), 0.0)),
                DType::Opaque { .. } => unreachable!(),
            }
        };
    }
    match src {
        DType::Bool => map_from!(RawBool),
        DType::I8 => map_from!(i8),
        DType::U8 => map_from!(u8),
        DType::I16 => map_from!(i16),
        DType::U16 => map_from!(u16),
        DType::I32 => map_from!(i32),
        DType::U32 => map_from!(u32),
        DType::I64 => map_from!(i64),
        DType::U64 => map_from!(u64),
        DType::F32 => map_from!(f32),
        DType::F64 => map_from!(f64),
        DType::C64 => match target {
            DType::C128 => a.map_unary(|z: Complex<f32>| Complex::new(z.re as f64, z.im as f64)),
            _ => unreachable!(),
        },
        DType::C128 => match target {
            DType::C64 => a.map_unary(|z: Complex<f64>| Complex::new(z.re as f32, z.im as f32)),
            _ => unreachable!(),
        },
        DType::Opaque { .. } => unreachable!(),
    }
}

fn c_copy_if_needed(a: &Array) -> Array {
    if a.is_c_contiguous() {
        a.clone()
    } else {
        a.copy(Order::C)
    }
}

fn reshape_c(a: &Array, shape: &[usize]) -> Result<Array> {
    let c = c_copy_if_needed(a);
    c.reshape(shape).ok_or(Error::ShapeMismatch)
}

fn make_intp_array(data: Vec<usize>, shape: &[usize]) -> Result<Array> {
    if size_of::<usize>() == 8 {
        let v: Vec<i64> = data.into_iter().map(|x| x as i64).collect();
        Array::from_vec(v, shape)
    } else {
        let v: Vec<i32> = data.into_iter().map(|x| x as i32).collect();
        Array::from_vec(v, shape)
    }
}

fn array_to_c_vec<T: Item>(a: &Array) -> Result<Vec<T>> {
    a.to_vec::<T>().ok_or(Error::IncompatibleDType {
        expected: T::DTYPE,
        got: a.dtype(),
    })
}

fn multiply_broadcast(a: &Array, b: &Array, run: DType) -> Result<Array> {
    let a = cast_array(a, run)?;
    let b = cast_array(b, run)?;
    macro_rules! mul_t {
        ($t:ty, $op:expr) => {
            a.map_binary::<$t, $t, $t>(&b, $op)
        };
    }
    match run {
        DType::Bool => mul_t!(RawBool, |x, y| x.multiply(y)),
        DType::I8 => mul_t!(i8, |x, y| x.multiply(y)),
        DType::U8 => mul_t!(u8, |x, y| x.multiply(y)),
        DType::I16 => mul_t!(i16, |x, y| x.multiply(y)),
        DType::U16 => mul_t!(u16, |x, y| x.multiply(y)),
        DType::I32 => mul_t!(i32, |x, y| x.multiply(y)),
        DType::U32 => mul_t!(u32, |x, y| x.multiply(y)),
        DType::I64 => mul_t!(i64, |x, y| x.multiply(y)),
        DType::U64 => mul_t!(u64, |x, y| x.multiply(y)),
        DType::F32 => mul_t!(f32, |x, y| x * y),
        DType::F64 => mul_t!(f64, |x, y| x * y),
        DType::C64 => mul_t!(Complex<f32>, |x, y| x * y),
        DType::C128 => mul_t!(Complex<f64>, |x, y| x * y),
        DType::Opaque { .. } => Err(Error::InvalidValue),
    }
}

// ============================================================================
// Products & Contractions
// ============================================================================

/// Matrix / vector product (`matmul`, `dot`, `inner`, `vdot`).
pub fn product(what: Product, a: &Array, b: &Array) -> Result<Array> {
    match what {
        Product::Matmul => matmul(a, b),
        Product::Dot => dot(a, b),
        Product::Inner => inner(a, b),
        Product::Vdot => vdot(a, b),
    }
}

trait FaerComplexScalar: crate::kernels::complex::ComplexFloat {
    type Faer: faer::traits::ComplexField + Copy;
    fn to_faer(z: Complex<Self>) -> Self::Faer;
    fn from_faer(z: Self::Faer) -> Complex<Self>;
}

impl FaerComplexScalar for f32 {
    type Faer = faer::c32;
    fn to_faer(z: Complex<f32>) -> faer::c32 {
        faer::c32::new(z.re, z.im)
    }
    fn from_faer(z: faer::c32) -> Complex<f32> {
        Complex::new(z.re, z.im)
    }
}

impl FaerComplexScalar for f64 {
    type Faer = faer::c64;
    fn to_faer(z: Complex<f64>) -> faer::c64 {
        faer::c64::new(z.re, z.im)
    }
    fn from_faer(z: faer::c64) -> Complex<f64> {
        Complex::new(z.re, z.im)
    }
}

fn matmul_complex_batch<F: FaerComplexScalar>(
    batch: &[usize],
    [m, k, n]: [usize; 3],
    a: &Array,
    b: &Array,
    out: &Array,
) -> Result<()>
where
    Complex<F>: Item,
{
    let stack = batch.len();
    let batch_count: usize = batch.iter().product();
    let sa = a.element_strides();
    let sb = b.element_strides();
    let so = out.element_strides();
    let a_base = a.as_ptr().cast::<Complex<F>>().cast_const();
    let b_base = b.as_ptr().cast::<Complex<F>>().cast_const();
    let o_base = out.as_ptr().cast::<Complex<F>>();
    let (sa_r, sa_c) = (sa[stack], sa[stack + 1]);
    let (sb_r, sb_c) = (sb[stack], sb[stack + 1]);
    let (so_r, so_c) = (so[stack], so[stack + 1]);

    let use_faer = m.min(k).min(n) > 1 && m.saturating_mul(k).saturating_mul(n) >= 216;
    let total_work = batch_count
        .saturating_mul(m)
        .saturating_mul(k)
        .saturating_mul(n);

    // SAFETY: `a`, `b`, and `out` are validated `Complex<F>` arrays with shape `batch + [m, k]` /
    // `batch + [k, n]` / `batch + [m, n]`, and `out` is uniquely allocated.
    let run_all = || {
        for b_idx in 0..batch_count {
            let mut rem = b_idx;
            let (mut oa, mut ob, mut oo) = (0isize, 0isize, 0isize);
            for d in (0..stack).rev() {
                let dim = batch[d];
                let coord = (rem % dim) as isize;
                rem /= dim;
                oa += coord * sa[d];
                ob += coord * sb[d];
                oo += coord * so[d];
            }
            if !use_faer {
                for i in 0..m as isize {
                    for j in 0..n as isize {
                        let mut acc = Complex::<F>::zero();
                        for p in 0..k as isize {
                            // SAFETY: coordinates are within bounds of `a` and `b`.
                            let av = unsafe { *a_base.offset(oa + i * sa_r + p * sa_c) };
                            let bv = unsafe { *b_base.offset(ob + p * sb_r + j * sb_c) };
                            acc += av * bv;
                        }
                        // SAFETY: `(i, j)` is within bounds of uniquely owned `out`.
                        unsafe {
                            o_base.offset(oo + i * so_r + j * so_c).write(acc);
                        }
                    }
                }
            } else {
                let ma = Mat::<F::Faer>::from_fn(m, k, |i, p| {
                    // SAFETY: within bounds of `a`.
                    let z = unsafe { *a_base.offset(oa + i as isize * sa_r + p as isize * sa_c) };
                    F::to_faer(z)
                });
                let mb = Mat::<F::Faer>::from_fn(k, n, |p, j| {
                    // SAFETY: within bounds of `b`.
                    let z = unsafe { *b_base.offset(ob + p as isize * sb_r + j as isize * sb_c) };
                    F::to_faer(z)
                });
                let mut mc = Mat::<F::Faer>::zeros(m, n);
                faer::linalg::matmul::matmul(
                    mc.as_mut(),
                    Accum::Replace,
                    ma.as_ref(),
                    mb.as_ref(),
                    F::to_faer(Complex::new(F::ONE, F::ZERO)),
                    get_global_parallelism(),
                );
                for i in 0..m {
                    for j in 0..n {
                        // SAFETY: within bounds of uniquely owned `out`.
                        unsafe {
                            o_base
                                .offset(oo + i as isize * so_r + j as isize * so_c)
                                .write(F::from_faer(mc[(i, j)]));
                        }
                    }
                }
            }
        }
    };

    if use_faer {
        // SAFETY: `a` and `b` are read-only while `out` is uniquely owned.
        unsafe { par::faer(total_work >= par::GEMM_THREADS, run_all) };
    } else {
        run_all();
    }
    Ok(())
}

/// `numpy.matmul`: matrix product of two arrays with stacked broadcasting up to 64D.
pub fn matmul(a: &Array, b: &Array) -> Result<Array> {
    if a.ndim() == 0 || b.ndim() == 0 {
        return Err(Error::ShapeMismatch);
    }
    let run = common_product_dtype(&[a.dtype(), b.dtype()])?;
    let a = cast_array(a, run)?;
    let b = cast_array(b, run)?;

    let a_1d = a.ndim() == 1;
    let b_1d = b.ndim() == 1;
    let a_mat = if a_1d {
        a.view(0, &[1, a.shape()[0]], &[0, a.strides()[0]])?
    } else {
        a.clone()
    };
    let b_mat = if b_1d {
        b.view(0, &[b.shape()[0], 1], &[b.strides()[0], 0])?
    } else {
        b.clone()
    };

    let (am, ak) = (
        a_mat.shape()[a_mat.ndim() - 2],
        a_mat.shape()[a_mat.ndim() - 1],
    );
    let (bk, bn) = (
        b_mat.shape()[b_mat.ndim() - 2],
        b_mat.shape()[b_mat.ndim() - 1],
    );
    if ak != bk {
        return Err(Error::ShapeMismatch);
    }
    let stack_a = &a_mat.shape()[..a_mat.ndim() - 2];
    let stack_b = &b_mat.shape()[..b_mat.ndim() - 2];
    let batch = broadcast_shapes(stack_a, stack_b)?;
    let stack = batch.len();

    let mut out_shape = Vec::with_capacity(stack + 2);
    out_shape.extend_from_slice(&batch);
    if !a_1d {
        out_shape.push(am);
    }
    if !b_1d {
        out_shape.push(bn);
    }
    if out_shape.len() > MAX_NDIM {
        return Err(Error::TooManyDims(out_shape.len()));
    }

    let out = Array::zeros(run, &out_shape, Order::C)?;
    if out.is_empty() || ak == 0 {
        return Ok(out);
    }

    let mut a_bshape = Vec::with_capacity(stack + 2);
    a_bshape.extend_from_slice(&batch);
    a_bshape.extend_from_slice(&[am, ak]);
    let mut b_bshape = Vec::with_capacity(stack + 2);
    b_bshape.extend_from_slice(&batch);
    b_bshape.extend_from_slice(&[ak, bn]);

    let a_b = a_mat.broadcast_to(&a_bshape)?;
    let b_b = b_mat.broadcast_to(&b_bshape)?;

    let mut out_bshape = Vec::with_capacity(stack + 2);
    out_bshape.extend_from_slice(&batch);
    out_bshape.extend_from_slice(&[am, bn]);
    let out_view = if out_shape.len() == stack + 2 {
        out.clone()
    } else {
        let mut strides = Dims::filled(stack + 2, 0)?;
        let mut ost = vec![0isize; stack + 2];
        let mut step = run.size() as isize;
        for idx in (0..stack + 2).rev() {
            if out_bshape[idx] > 0 {
                ost[idx] = step;
                step *= out_bshape[idx] as isize;
            }
            strides[idx] = out_bshape[idx];
        }
        let _ = strides;
        out.view(0, &out_bshape, &ost)?
    };

    if run == DType::C64 {
        matmul_complex_batch::<f32>(&batch, [am, ak, bn], &a_b, &b_b, &out_view)?;
        return Ok(out);
    }
    if run == DType::C128 {
        matmul_complex_batch::<f64>(&batch, [am, ak, bn], &a_b, &b_b, &out_view)?;
        return Ok(out);
    }

    let sa = a_b.element_strides();
    let sb = b_b.element_strides();
    let so = out_view.element_strides();

    macro_rules! run_real {
        ($t:ty) => {{
            // SAFETY: `a_b`, `b_b`, and `out_view` have matching broadcasted batch/matrix shapes
            // and `out_view` is uniquely owned.
            unsafe {
                matmul_raw::<$t>(
                    &batch,
                    [am, ak, bn],
                    (a_b.as_ptr().cast(), &sa),
                    (b_b.as_ptr().cast(), &sb),
                    (out_view.as_ptr().cast(), &so),
                );
            }
        }};
    }
    match run {
        DType::Bool => run_real!(RawBool),
        DType::I8 => run_real!(i8),
        DType::U8 => run_real!(u8),
        DType::I16 => run_real!(i16),
        DType::U16 => run_real!(u16),
        DType::I32 => run_real!(i32),
        DType::U32 => run_real!(u32),
        DType::I64 => run_real!(i64),
        DType::U64 => run_real!(u64),
        DType::F32 => run_real!(f32),
        DType::F64 => run_real!(f64),
        DType::C64 | DType::C128 | DType::Opaque { .. } => unreachable!(),
    }
    Ok(out)
}

fn flat_dot_sum(a: &Array, b: &Array, run: DType, conjugate_a: bool) -> Result<Array> {
    let a = cast_array(a, run)?;
    let b = cast_array(b, run)?;
    let out = Array::zeros(run, &[], Order::C)?;
    if a.is_empty() {
        return Ok(out);
    }
    let a_c = c_copy_if_needed(&a);
    let b_c = c_copy_if_needed(&b);
    macro_rules! sum_t {
        ($t:ty) => {{
            let sa = a_c.as_slice::<$t>().expect("C-contiguous");
            let sb = b_c.as_slice::<$t>().expect("C-contiguous");
            let mut acc = <$t>::default();
            for (&x, &y) in sa.iter().zip(sb.iter()) {
                acc = acc.add(x.multiply(y));
            }
            out.set_scalar(&[], ScalarItemExt::from_item(acc))?;
        }};
    }
    match run {
        DType::Bool => sum_t!(RawBool),
        DType::I8 => sum_t!(i8),
        DType::U8 => sum_t!(u8),
        DType::I16 => sum_t!(i16),
        DType::U16 => sum_t!(u16),
        DType::I32 => sum_t!(i32),
        DType::U32 => sum_t!(u32),
        DType::I64 => sum_t!(i64),
        DType::U64 => sum_t!(u64),
        DType::F32 => sum_t!(f32),
        DType::F64 => sum_t!(f64),
        DType::C64 => {
            let sa = a_c.as_slice::<Complex<f32>>().expect("C-contiguous");
            let sb = b_c.as_slice::<Complex<f32>>().expect("C-contiguous");
            let mut acc = Complex::<f32>::zero();
            for (&x, &y) in sa.iter().zip(sb.iter()) {
                let lhs = if conjugate_a { x.conj() } else { x };
                acc += lhs * y;
            }
            out.set_scalar(&[], Scalar::C64(acc))?;
        }
        DType::C128 => {
            let sa = a_c.as_slice::<Complex<f64>>().expect("C-contiguous");
            let sb = b_c.as_slice::<Complex<f64>>().expect("C-contiguous");
            let mut acc = Complex::<f64>::zero();
            for (&x, &y) in sa.iter().zip(sb.iter()) {
                let lhs = if conjugate_a { x.conj() } else { x };
                acc += lhs * y;
            }
            out.set_scalar(&[], Scalar::C128(acc))?;
        }
        DType::Opaque { .. } => unreachable!(),
    }
    Ok(out)
}

trait ScalarItemExt: Item {
    fn from_item(v: Self) -> Scalar;
}
impl ScalarItemExt for RawBool {
    fn from_item(v: Self) -> Scalar {
        Scalar::Bool(bool::from(v))
    }
}
impl ScalarItemExt for i8 {
    fn from_item(v: Self) -> Scalar {
        Scalar::I8(v)
    }
}
impl ScalarItemExt for u8 {
    fn from_item(v: Self) -> Scalar {
        Scalar::U8(v)
    }
}
impl ScalarItemExt for i16 {
    fn from_item(v: Self) -> Scalar {
        Scalar::I16(v)
    }
}
impl ScalarItemExt for u16 {
    fn from_item(v: Self) -> Scalar {
        Scalar::U16(v)
    }
}
impl ScalarItemExt for i32 {
    fn from_item(v: Self) -> Scalar {
        Scalar::I32(v)
    }
}
impl ScalarItemExt for u32 {
    fn from_item(v: Self) -> Scalar {
        Scalar::U32(v)
    }
}
impl ScalarItemExt for i64 {
    fn from_item(v: Self) -> Scalar {
        Scalar::I64(v)
    }
}
impl ScalarItemExt for u64 {
    fn from_item(v: Self) -> Scalar {
        Scalar::U64(v)
    }
}
impl ScalarItemExt for f32 {
    fn from_item(v: Self) -> Scalar {
        Scalar::F32(v)
    }
}
impl ScalarItemExt for f64 {
    fn from_item(v: Self) -> Scalar {
        Scalar::F64(v)
    }
}
impl ScalarItemExt for Complex<f32> {
    fn from_item(v: Self) -> Scalar {
        Scalar::C64(v)
    }
}
impl ScalarItemExt for Complex<f64> {
    fn from_item(v: Self) -> Scalar {
        Scalar::C128(v)
    }
}

/// `numpy.dot`: full N-D dot product matching NumPy semantics.
pub fn dot(a: &Array, b: &Array) -> Result<Array> {
    let run = common_product_dtype(&[a.dtype(), b.dtype()])?;
    match (a.ndim(), b.ndim()) {
        (0, _) | (_, 0) => multiply_broadcast(a, b, run),
        (1, 1) => {
            if a.shape()[0] != b.shape()[0] {
                return Err(Error::ShapeMismatch);
            }
            flat_dot_sum(a, b, run, false)
        }
        (2, 2) => matmul(a, b),
        (na, 1) => tensordot(a, b, &[na - 1], &[0]),
        (na, nb) => tensordot(a, b, &[na - 1], &[nb - 2]),
    }
}

/// `numpy.vdot`: flattened dot product conjugating the first argument when complex.
pub fn vdot(a: &Array, b: &Array) -> Result<Array> {
    let run = common_product_dtype(&[a.dtype(), b.dtype()])?;
    if a.len() != b.len() {
        return Err(Error::ShapeMismatch);
    }
    flat_dot_sum(a, b, run, true)
}

/// `numpy.inner`: inner product over the last axes of `a` and `b`.
pub fn inner(a: &Array, b: &Array) -> Result<Array> {
    let run = common_product_dtype(&[a.dtype(), b.dtype()])?;
    if a.ndim() == 0 || b.ndim() == 0 {
        return multiply_broadcast(a, b, run);
    }
    tensordot(a, b, &[a.ndim() - 1], &[b.ndim() - 1])
}

/// `numpy.outer`: outer product of two arrays (flattened in C-order if non-1D).
pub fn outer(a: &Array, b: &Array) -> Result<Array> {
    let run = common_product_dtype(&[a.dtype(), b.dtype()])?;
    let a = cast_array(a, run)?;
    let b = cast_array(b, run)?;
    let a_flat = reshape_c(&a, &[a.len(), 1])?;
    let b_flat = reshape_c(&b, &[1, b.len()])?;
    multiply_broadcast(&a_flat, &b_flat, run)
}

/// `numpy.cross`: cross product of length-3 vectors along `axis`, broadcasting remaining axes.
pub fn cross(a: &Array, b: &Array, axis: isize) -> Result<Array> {
    if a.ndim() == 0 || b.ndim() == 0 {
        return Err(Error::ShapeMismatch);
    }
    let ax_a = resolve_axis(axis, a.ndim())?;
    let ax_b = resolve_axis(axis, b.ndim())?;
    if a.shape()[ax_a] != 3 || b.shape()[ax_b] != 3 {
        return Err(Error::ShapeMismatch);
    }
    let run = common_product_dtype(&[a.dtype(), b.dtype()])?;
    if run == DType::Bool {
        return Err(Error::InvalidValue);
    }
    let a = cast_array(a, run)?;
    let b = cast_array(b, run)?;

    let move_last = |x: &Array, ax: usize| -> Result<Array> {
        let mut perm: Vec<usize> = (0..x.ndim()).filter(|&i| i != ax).collect();
        perm.push(ax);
        x.permute(&perm)
    };
    let a_m = move_last(&a, ax_a)?;
    let b_m = move_last(&b, ax_b)?;
    let moved_shape = broadcast_shapes(a_m.shape(), b_m.shape())?;
    let ndim = moved_shape.len();
    let a_b = a_m.broadcast_to(&moved_shape)?;
    let b_b = b_m.broadcast_to(&moved_shape)?;

    let out_ax = resolve_axis(axis, ndim)?;
    let mut final_shape = moved_shape[..ndim - 1].to_vec();
    final_shape.insert(out_ax, 3);
    let out = Array::zeros(run, &final_shape, Order::C)?;
    if out.is_empty() {
        return Ok(out);
    }
    let out_m = move_last(&out, out_ax)?;
    let sa = a_b.element_strides();
    let sb = b_b.element_strides();
    let so = out_m.element_strides();

    if run == DType::C64 || run == DType::C128 {
        let batch = &moved_shape[..ndim - 1];
        let batch_count: usize = batch.iter().product();
        let (sa3, sb3, so3) = (sa[ndim - 1], sb[ndim - 1], so[ndim - 1]);
        let run_c = |mut f: Box<dyn FnMut(isize, isize, isize)>| {
            for b_idx in 0..batch_count {
                let mut rem = b_idx;
                let (mut oa, mut ob, mut oo) = (0isize, 0isize, 0isize);
                for d in (0..ndim - 1).rev() {
                    let dim = batch[d];
                    let coord = (rem % dim) as isize;
                    rem /= dim;
                    oa += coord * sa[d];
                    ob += coord * sb[d];
                    oo += coord * so[d];
                }
                f(oa, ob, oo);
            }
        };
        if run == DType::C64 {
            let pa = a_b.as_ptr().cast::<Complex<f32>>().cast_const();
            let pb = b_b.as_ptr().cast::<Complex<f32>>().cast_const();
            let po = out_m.as_ptr().cast::<Complex<f32>>();
            run_c(Box::new(move |oa, ob, oo| {
                for (j, k, l) in [(0isize, 1isize, 2isize), (1, 2, 0), (2, 0, 1)] {
                    // SAFETY: indices `0..3` along the vector axis and `oa/ob/oo` are in bounds.
                    unsafe {
                        let ak = *pa.offset(oa + k * sa3);
                        let al = *pa.offset(oa + l * sa3);
                        let bk = *pb.offset(ob + k * sb3);
                        let bl = *pb.offset(ob + l * sb3);
                        po.offset(oo + j * so3).write(ak * bl - al * bk);
                    }
                }
            }));
        } else {
            let pa = a_b.as_ptr().cast::<Complex<f64>>().cast_const();
            let pb = b_b.as_ptr().cast::<Complex<f64>>().cast_const();
            let po = out_m.as_ptr().cast::<Complex<f64>>();
            run_c(Box::new(move |oa, ob, oo| {
                for (j, k, l) in [(0isize, 1isize, 2isize), (1, 2, 0), (2, 0, 1)] {
                    // SAFETY: indices `0..3` along the vector axis and `oa/ob/oo` are in bounds.
                    unsafe {
                        let ak = *pa.offset(oa + k * sa3);
                        let al = *pa.offset(oa + l * sa3);
                        let bk = *pb.offset(ob + k * sb3);
                        let bl = *pb.offset(ob + l * sb3);
                        po.offset(oo + j * so3).write(ak * bl - al * bk);
                    }
                }
            }));
        }
        return Ok(out);
    }

    macro_rules! run_cross {
        ($t:ty) => {{
            // SAFETY: `a_b`, `b_b`, and `out_m` have matching broadcasted shapes and valid strides.
            unsafe {
                cross_raw::<$t>(
                    &moved_shape[..ndim - 1],
                    (a_b.as_ptr().cast(), &sa),
                    (b_b.as_ptr().cast(), &sb),
                    (out_m.as_ptr().cast(), &so),
                );
            }
        }};
    }
    match run {
        DType::I8 => run_cross!(i8),
        DType::U8 => run_cross!(u8),
        DType::I16 => run_cross!(i16),
        DType::U16 => run_cross!(u16),
        DType::I32 => run_cross!(i32),
        DType::U32 => run_cross!(u32),
        DType::I64 => run_cross!(i64),
        DType::U64 => run_cross!(u64),
        DType::F32 => run_cross!(f32),
        DType::F64 => run_cross!(f64),
        _ => unreachable!(),
    }
    Ok(out)
}

/// `numpy.linalg.matvec`: matrix-vector product `(..., m, n) @ (..., n) -> (..., m)`.
pub fn matvec(a: &Array, b: &Array) -> Result<Array> {
    if a.ndim() < 2 || b.ndim() < 1 {
        return Err(Error::ShapeMismatch);
    }
    let mut b_shape = b.shape().to_vec();
    let mut b_strides = b.strides().to_vec();
    b_shape.push(1);
    b_strides.push(0);
    let b_mat = b.view(0, &b_shape, &b_strides)?;
    let res = matmul(a, &b_mat)?;
    let nd = res.ndim();
    let squeezed: Vec<usize> = res.shape()[..nd - 1].to_vec();
    reshape_c(&res, &squeezed)
}

/// `numpy.linalg.vecmat`: vector-matrix product `(..., n) @ (..., n, m) -> (..., m)`.
pub fn vecmat(a: &Array, b: &Array) -> Result<Array> {
    if a.ndim() < 1 || b.ndim() < 2 {
        return Err(Error::ShapeMismatch);
    }
    let mut a_shape = a.shape().to_vec();
    let mut a_strides = a.strides().to_vec();
    let pos = a.ndim() - 1;
    a_shape.insert(pos, 1);
    a_strides.insert(pos, 0);
    let a_mat = a.view(0, &a_shape, &a_strides)?;
    let res = matmul(&a_mat, b)?;
    let nd = res.ndim();
    let mut squeezed = res.shape()[..nd - 2].to_vec();
    squeezed.push(res.shape()[nd - 1]);
    reshape_c(&res, &squeezed)
}

/// `numpy.linalg.vecdot`: vector dot product along `axis` (conjugating `a` when complex).
pub fn vecdot(a: &Array, b: &Array, axis: isize) -> Result<Array> {
    if a.ndim() == 0 || b.ndim() == 0 {
        return Err(Error::ShapeMismatch);
    }
    let ax_a = resolve_axis(axis, a.ndim())?;
    let ax_b = resolve_axis(axis, b.ndim())?;
    let k = a.shape()[ax_a];
    if k != b.shape()[ax_b] {
        return Err(Error::ShapeMismatch);
    }
    let run = common_product_dtype(&[a.dtype(), b.dtype()])?;
    let a = cast_array(a, run)?;
    let b = cast_array(b, run)?;

    let move_last = |x: &Array, ax: usize| -> Result<Array> {
        let mut perm: Vec<usize> = (0..x.ndim()).filter(|&i| i != ax).collect();
        perm.push(ax);
        x.permute(&perm)
    };
    let a_m = move_last(&a, ax_a)?;
    let b_m = move_last(&b, ax_b)?;
    let batch = broadcast_shapes(
        &a_m.shape()[..a_m.ndim() - 1],
        &b_m.shape()[..b_m.ndim() - 1],
    )?;
    let mut bcast_shape = batch.to_vec();
    bcast_shape.push(k);
    let a_b = a_m.broadcast_to(&bcast_shape)?;
    let b_b = b_m.broadcast_to(&bcast_shape)?;

    let out = Array::zeros(run, &batch, Order::C)?;
    if out.is_empty() || k == 0 {
        return Ok(out);
    }

    let sa = a_b.element_strides();
    let sb = b_b.element_strides();
    let batch_count: usize = batch.iter().product();
    let nd = bcast_shape.len();
    let (sa_k, sb_k) = (sa[nd - 1], sb[nd - 1]);

    macro_rules! sum_lanes {
        ($t:ty, $conj:expr) => {{
            let pa = a_b.as_ptr().cast::<$t>().cast_const();
            let pb = b_b.as_ptr().cast::<$t>().cast_const();
            let po = out.as_ptr().cast::<$t>();
            for idx in 0..batch_count {
                let mut rem = idx;
                let (mut oa, mut ob) = (0isize, 0isize);
                for d in (0..nd - 1).rev() {
                    let dim = batch[d];
                    let c = (rem % dim) as isize;
                    rem /= dim;
                    oa += c * sa[d];
                    ob += c * sb[d];
                }
                let mut acc = <$t>::default();
                for p in 0..k as isize {
                    // SAFETY: `oa + p * sa_k` and `ob + p * sb_k` are in bounds of `a_b`/`b_b`.
                    let av = unsafe { *pa.offset(oa + p * sa_k) };
                    let bv = unsafe { *pb.offset(ob + p * sb_k) };
                    acc = ($conj)(acc, av, bv);
                }
                // SAFETY: `idx < out.len()` and `out` is contiguous & uniquely owned.
                unsafe { po.add(idx).write(acc) };
            }
        }};
    }
    match run {
        DType::Bool => sum_lanes!(RawBool, |acc: RawBool, x: RawBool, y: RawBool| acc
            .add(x.multiply(y))),
        DType::I8 => sum_lanes!(i8, |acc: i8, x: i8, y: i8| acc.add(x.multiply(y))),
        DType::U8 => sum_lanes!(u8, |acc: u8, x: u8, y: u8| acc.add(x.multiply(y))),
        DType::I16 => sum_lanes!(i16, |acc: i16, x: i16, y: i16| acc.add(x.multiply(y))),
        DType::U16 => sum_lanes!(u16, |acc: u16, x: u16, y: u16| acc.add(x.multiply(y))),
        DType::I32 => sum_lanes!(i32, |acc: i32, x: i32, y: i32| acc.add(x.multiply(y))),
        DType::U32 => sum_lanes!(u32, |acc: u32, x: u32, y: u32| acc.add(x.multiply(y))),
        DType::I64 => sum_lanes!(i64, |acc: i64, x: i64, y: i64| acc.add(x.multiply(y))),
        DType::U64 => sum_lanes!(u64, |acc: u64, x: u64, y: u64| acc.add(x.multiply(y))),
        DType::F32 => sum_lanes!(f32, |acc: f32, x: f32, y: f32| acc + x * y),
        DType::F64 => sum_lanes!(f64, |acc: f64, x: f64, y: f64| acc + x * y),
        DType::C64 => sum_lanes!(
            Complex<f32>,
            |acc: Complex<f32>, x: Complex<f32>, y: Complex<f32>| acc + x.conj() * y
        ),
        DType::C128 => sum_lanes!(
            Complex<f64>,
            |acc: Complex<f64>, x: Complex<f64>, y: Complex<f64>| acc + x.conj() * y
        ),
        DType::Opaque { .. } => unreachable!(),
    }
    Ok(out)
}

/// `numpy.kron`: Kronecker product of two arrays.
pub fn kron(a: &Array, b: &Array) -> Result<Array> {
    let run = common_product_dtype(&[a.dtype(), b.dtype()])?;
    let ndim = a.ndim().max(b.ndim());
    if ndim == 0 {
        return multiply_broadcast(a, b, run);
    }
    let a = cast_array(a, run)?;
    let b = cast_array(b, run)?;

    let mut pa = vec![1usize; ndim];
    let mut pb = vec![1usize; ndim];
    pa[ndim - a.ndim()..].copy_from_slice(a.shape());
    pb[ndim - b.ndim()..].copy_from_slice(b.shape());
    let mut out_shape = Vec::with_capacity(ndim);
    for i in 0..ndim {
        out_shape.push(pa[i].checked_mul(pb[i]).ok_or(Error::Overflow)?);
    }
    if ndim * 2 > MAX_NDIM {
        let out = Array::zeros(run, &out_shape, Order::C)?;
        if out.is_empty() {
            return Ok(out);
        }
        let ac = c_copy_if_needed(&a);
        let bc = c_copy_if_needed(&b);
        let total = out.len();
        for idx in 0..total {
            let mut rem = idx;
            let (mut ia, mut ib) = (0usize, 0usize);
            let (mut sa_acc, mut sb_acc) = (1usize, 1usize);
            for d in (0..ndim).rev() {
                let od = out_shape[d];
                let coord = rem % od;
                rem /= od;
                let ca = coord / pb[d];
                let cb = coord % pb[d];
                ia += ca * sa_acc;
                ib += cb * sb_acc;
                sa_acc *= pa[d];
                sb_acc *= pb[d];
            }
            let va = ac.item_flat(ia)?;
            let vb = bc.item_flat(ib)?;
            let val = match run {
                DType::C64 => Scalar::C64(va.to_c128().into_c64() * vb.to_c128().into_c64()),
                DType::C128 => Scalar::C128(va.to_c128() * vb.to_c128()),
                _ => {
                    let p = va.to_f64().unwrap_or(0.0) * vb.to_f64().unwrap_or(0.0);
                    Scalar::F64(p).cast_unsafe(run)?
                }
            };
            let mut coord = vec![0usize; ndim];
            let mut r2 = idx;
            for d in (0..ndim).rev() {
                coord[d] = r2 % out_shape[d];
                r2 /= out_shape[d];
            }
            out.set_scalar(&coord, val)?;
        }
        return Ok(out);
    }

    // Interleaved 2*ndim view: [pa[0], pb[0], ..., pa[n-1], pb[n-1]] -> multiply_broadcast -> reshape.
    let mut inter_a = Vec::with_capacity(2 * ndim);
    let mut inter_b = Vec::with_capacity(2 * ndim);
    for i in 0..ndim {
        inter_a.push(pa[i]);
        inter_a.push(1);
        inter_b.push(1);
        inter_b.push(pb[i]);
    }
    let aa = reshape_c(&a, &inter_a)?;
    let bb = reshape_c(&b, &inter_b)?;
    let prod = multiply_broadcast(&aa, &bb, run)?;
    reshape_c(&prod, &out_shape)
}

trait C128Ext {
    fn into_c64(self) -> Complex<f32>;
}
impl C128Ext for Complex<f64> {
    fn into_c64(self) -> Complex<f32> {
        Complex::new(self.re as f32, self.im as f32)
    }
}

/// `numpy.tensordot`: tensor contraction along `axes_a` and `axes_b`.
pub fn tensordot(a: &Array, b: &Array, axes_a: &[usize], axes_b: &[usize]) -> Result<Array> {
    if axes_a.len() != axes_b.len() {
        return Err(Error::ShapeMismatch);
    }
    let run = common_product_dtype(&[a.dtype(), b.dtype()])?;
    let mut seen_a = vec![false; a.ndim()];
    for &ax in axes_a {
        if ax >= a.ndim() {
            return Err(Error::AxisOutOfRange {
                axis: ax,
                ndim: a.ndim(),
            });
        }
        if std::mem::replace(&mut seen_a[ax], true) {
            return Err(Error::InvalidValue);
        }
    }
    let mut seen_b = vec![false; b.ndim()];
    for &ax in axes_b {
        if ax >= b.ndim() {
            return Err(Error::AxisOutOfRange {
                axis: ax,
                ndim: b.ndim(),
            });
        }
        if std::mem::replace(&mut seen_b[ax], true) {
            return Err(Error::InvalidValue);
        }
    }
    for (&aa, &ab) in axes_a.iter().zip(axes_b) {
        if a.shape()[aa] != b.shape()[ab] {
            return Err(Error::ShapeMismatch);
        }
    }

    let free_a: Vec<usize> = (0..a.ndim()).filter(|ax| !seen_a[*ax]).collect();
    let free_b: Vec<usize> = (0..b.ndim()).filter(|ax| !seen_b[*ax]).collect();
    if free_a.len() + free_b.len() > MAX_NDIM {
        return Err(Error::TooManyDims(free_a.len() + free_b.len()));
    }

    let mut out_shape = Vec::with_capacity(free_a.len() + free_b.len());
    let mut prod_fa = 1usize;
    for &ax in &free_a {
        out_shape.push(a.shape()[ax]);
        prod_fa *= a.shape()[ax];
    }
    let mut prod_fb = 1usize;
    for &ax in &free_b {
        out_shape.push(b.shape()[ax]);
        prod_fb *= b.shape()[ax];
    }
    let prod_k: usize = axes_a.iter().map(|&ax| a.shape()[ax]).product();

    let perm_a: Vec<usize> = free_a.iter().chain(axes_a).copied().collect();
    let perm_b: Vec<usize> = axes_b.iter().chain(&free_b).copied().collect();
    let a = cast_array(a, run)?.permute(&perm_a)?;
    let b = cast_array(b, run)?.permute(&perm_b)?;

    if out_shape.is_empty() {
        return flat_dot_sum(&a, &b, run, false);
    }
    let a2 = reshape_c(&a, &[prod_fa, prod_k])?;
    let b2 = reshape_c(&b, &[prod_k, prod_fb])?;
    let prod = matmul(&a2, &b2)?;
    reshape_c(&prod, &out_shape)
}

/// `numpy.linalg.multi_dot`: optimal-parenthesization matrix chain product of 2+ 1D/2D arrays.
pub fn multi_dot(arrays: &[&Array]) -> Result<Array> {
    if arrays.len() < 2 {
        return Err(Error::ShapeMismatch);
    }
    let n = arrays.len();
    for (i, a) in arrays.iter().enumerate() {
        let nd = a.ndim();
        if nd == 0 || nd > 2 || (i > 0 && i + 1 < n && nd != 2) {
            return Err(Error::ShapeMismatch);
        }
    }
    let dtypes: Vec<DType> = arrays.iter().map(|a| a.dtype()).collect();
    let run = common_product_dtype(&dtypes)?;
    let casted: Vec<Array> = arrays
        .iter()
        .map(|a| cast_array(a, run))
        .collect::<Result<_>>()?;

    let mut dims = Vec::with_capacity(n + 1);
    let first = &casted[0];
    if first.ndim() == 1 {
        dims.push(1usize);
        dims.push(first.shape()[0]);
    } else {
        dims.push(first.shape()[0]);
        dims.push(first.shape()[1]);
    }
    for (i, a) in casted.iter().enumerate().skip(1) {
        let (rows, cols) = if a.ndim() == 1 {
            (a.shape()[0], 1usize)
        } else {
            (a.shape()[0], a.shape()[1])
        };
        if rows != dims[i] {
            return Err(Error::ShapeMismatch);
        }
        dims.push(cols);
    }

    if n == 2 {
        return matmul(&casted[0], &casted[1]);
    }

    let mut cost = vec![vec![0u128; n]; n];
    let mut split = vec![vec![0usize; n]; n];
    for len in 2..=n {
        for i in 0..=n - len {
            let j = i + len - 1;
            let mut best = u128::MAX;
            let mut best_k = i;
            for k in i..j {
                let c = cost[i][k].saturating_add(cost[k + 1][j]).saturating_add(
                    (dims[i] as u128) * (dims[k + 1] as u128) * (dims[j + 1] as u128),
                );
                if c < best {
                    best = c;
                    best_k = k;
                }
            }
            cost[i][j] = best;
            split[i][j] = best_k;
        }
    }

    fn eval_chain(arrays: &[Array], split: &[Vec<usize>], i: usize, j: usize) -> Result<Array> {
        if i == j {
            return Ok(arrays[i].clone());
        }
        if i + 1 == j {
            return matmul(&arrays[i], &arrays[j]);
        }
        let k = split[i][j];
        let lhs = eval_chain(arrays, split, i, k)?;
        let rhs = eval_chain(arrays, split, k + 1, j)?;
        matmul(&lhs, &rhs)
    }

    eval_chain(&casted, &split, 0, n - 1)
}

/// `numpy.einsum_path`: computes contraction order and cost report for an einsum subscript string.
pub fn einsum_path(
    subscripts: &str,
    shapes: &[&[usize]],
    optimize: EinsumOptimize,
) -> Result<EinsumPath> {
    let spec = parse_subscripts(subscripts, shapes)?;
    Ok(kernel_einsum_path(&spec, optimize))
}

fn einsum_keep_order(spec: &EinsumSpec, ops: &[&Array]) -> Vec<usize> {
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
            let mut s = vec![0isize; labels.len()];
            for ((l, &n), &stride) in input.iter().zip(op.shape()).zip(op.strides()) {
                if n != 1 {
                    s[labels.iter().position(|x| x == l).expect("label")] += stride;
                }
            }
            s
        })
        .collect();
    let stride_refs: Vec<&[isize]> = strides.iter().map(Vec::as_slice).collect();
    let Ok(order) = axis_order(labels.len(), &stride_refs) else {
        return (0..n_out).collect();
    };
    order.iter().copied().filter(|&a| a < n_out).collect()
}

fn collapse_single_operand(
    a: &Array,
    labels: &[usize],
    dim_sizes: &[usize],
) -> Result<(Array, Vec<usize>)> {
    let mut unique_labels = Vec::new();
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for (ax, &lbl) in labels.iter().enumerate() {
        if let Some(pos) = unique_labels.iter().position(|&l| l == lbl) {
            groups[pos].push(ax);
        } else {
            unique_labels.push(lbl);
            groups.push(vec![ax]);
        }
    }
    let has_repeats = groups.iter().any(|g| g.len() > 1);
    let mut bcast_target = Vec::with_capacity(unique_labels.len());
    let mut needs_bcast = false;
    for (pos, &lbl) in unique_labels.iter().enumerate() {
        let target_sz = dim_sizes[lbl];
        let src_sz = a.shape()[groups[pos][0]];
        if src_sz != target_sz {
            if src_sz == 1 {
                needs_bcast = true;
            } else {
                return Err(Error::ShapeMismatch);
            }
        }
        bcast_target.push(target_sz);
    }
    if !has_repeats {
        let arr = if needs_bcast {
            a.broadcast_to(&bcast_target)?.copy(Order::C)
        } else {
            a.clone()
        };
        return Ok((arr, unique_labels));
    }
    let out_shape: Vec<usize> = unique_labels.iter().map(|&l| dim_sizes[l]).collect();
    if out_shape.contains(&0) {
        return Ok((
            Array::zeros(a.dtype(), &out_shape, Order::C)?,
            unique_labels,
        ));
    }
    let mut diag_strides = Vec::with_capacity(unique_labels.len());
    for (pos, g) in groups.iter().enumerate() {
        let lbl = unique_labels[pos];
        if a.shape()[g[0]] != dim_sizes[lbl] {
            diag_strides.push(0);
        } else {
            let s: isize = g.iter().map(|&ax| a.strides()[ax]).sum();
            diag_strides.push(s);
        }
    }
    let view = a.view(0, &out_shape, &diag_strides)?;
    Ok((view.copy(Order::C), unique_labels))
}

fn sum_axes(a: &Array, axes_to_sum: &[usize]) -> Result<Array> {
    if axes_to_sum.is_empty() {
        return Ok(a.clone());
    }
    let nd = a.ndim();
    let mut is_sum = vec![false; nd];
    for &ax in axes_to_sum {
        is_sum[ax] = true;
    }
    let kept: Vec<usize> = (0..nd).filter(|&i| !is_sum[i]).collect();
    let out_shape: Vec<usize> = kept.iter().map(|&i| a.shape()[i]).collect();
    let red_count: usize = axes_to_sum.iter().map(|&i| a.shape()[i]).product();
    let dt = a.dtype();
    let out = Array::zeros(dt, &out_shape, Order::C)?;
    if out.is_empty() || red_count == 0 {
        return Ok(out);
    }

    let mut perm = kept;
    perm.extend_from_slice(axes_to_sum);
    let ordered = c_copy_if_needed(&a.permute(&perm)?);
    let out_count = out.len();

    macro_rules! sum_t {
        ($t:ty, $add:expr) => {{
            let src = ordered.as_slice::<$t>().expect("C-contiguous");
            let mut accs = vec![<$t>::default(); out_count];
            for b in 0..out_count {
                let chunk = &src[b * red_count..(b + 1) * red_count];
                let mut acc = <$t>::default();
                for &x in chunk {
                    acc = ($add)(acc, x);
                }
                accs[b] = acc;
            }
            Array::from_vec(accs, &out_shape)
        }};
    }
    match dt {
        DType::Bool => sum_t!(RawBool, |a: RawBool, b: RawBool| a.add(b)),
        DType::I8 => sum_t!(i8, |a: i8, b: i8| a.add(b)),
        DType::U8 => sum_t!(u8, |a: u8, b: u8| a.add(b)),
        DType::I16 => sum_t!(i16, |a: i16, b: i16| a.add(b)),
        DType::U16 => sum_t!(u16, |a: u16, b: u16| a.add(b)),
        DType::I32 => sum_t!(i32, |a: i32, b: i32| a.add(b)),
        DType::U32 => sum_t!(u32, |a: u32, b: u32| a.add(b)),
        DType::I64 => sum_t!(i64, |a: i64, b: i64| a.add(b)),
        DType::U64 => sum_t!(u64, |a: u64, b: u64| a.add(b)),
        DType::F32 => sum_t!(f32, |a: f32, b: f32| a + b),
        DType::F64 => sum_t!(f64, |a: f64, b: f64| a + b),
        DType::C64 => sum_t!(Complex<f32>, |a: Complex<f32>, b: Complex<f32>| a + b),
        DType::C128 => sum_t!(Complex<f64>, |a: Complex<f64>, b: Complex<f64>| a + b),
        DType::Opaque { .. } => Err(Error::InvalidValue),
    }
}

fn sum_unused_labels(
    arr: Array,
    labels: &[usize],
    keep: &BTreeSet<usize>,
) -> Result<(Array, Vec<usize>)> {
    let mut kept_lbls = Vec::new();
    let mut dropped = Vec::new();
    for (i, &lbl) in labels.iter().enumerate() {
        if keep.contains(&lbl) {
            kept_lbls.push(lbl);
        } else {
            dropped.push(i);
        }
    }
    if dropped.is_empty() {
        return Ok((arr, kept_lbls));
    }
    Ok((sum_axes(&arr, &dropped)?, kept_lbls))
}

fn contract_pair_arrays(
    (a, la): (Array, Vec<usize>),
    (b, lb): (Array, Vec<usize>),
    keep: &BTreeSet<usize>,
) -> Result<(Array, Vec<usize>)> {
    let mut keep_a = keep.clone();
    keep_a.extend(lb.iter().copied());
    let mut keep_b = keep.clone();
    keep_b.extend(la.iter().copied());
    let (a, la) = sum_unused_labels(a, &la, &keep_a)?;
    let (b, lb) = sum_unused_labels(b, &lb, &keep_b)?;

    let mut batch_lbls = Vec::new();
    let mut contract_lbls = Vec::new();
    let mut free_a_lbls = Vec::new();
    let mut free_b_lbls = Vec::new();

    for &lbl in &la {
        if lb.contains(&lbl) {
            if keep.contains(&lbl) {
                batch_lbls.push(lbl);
            } else {
                contract_lbls.push(lbl);
            }
        } else {
            free_a_lbls.push(lbl);
        }
    }
    for &lbl in &lb {
        if !la.contains(&lbl) {
            free_b_lbls.push(lbl);
        }
    }

    let ax_of = |lbls: &[usize], targets: &[usize]| -> Vec<usize> {
        targets
            .iter()
            .map(|t| lbls.iter().position(|x| x == t).unwrap())
            .collect()
    };
    let perm_a = [
        ax_of(&la, &batch_lbls),
        ax_of(&la, &free_a_lbls),
        ax_of(&la, &contract_lbls),
    ]
    .concat();
    let perm_b = [
        ax_of(&lb, &batch_lbls),
        ax_of(&lb, &contract_lbls),
        ax_of(&lb, &free_b_lbls),
    ]
    .concat();

    let pa = a.permute(&perm_a)?;
    let pb = b.permute(&perm_b)?;
    let dim_of = |lbls: &[usize], arr: &Array, set: &[usize]| -> usize {
        set.iter()
            .map(|t| arr.shape()[lbls.iter().position(|x| x == t).unwrap()])
            .product()
    };
    let batch_sz = dim_of(&la, &a, &batch_lbls);
    let m = dim_of(&la, &a, &free_a_lbls);
    let k = dim_of(&la, &a, &contract_lbls);
    let n = dim_of(&lb, &b, &free_b_lbls);

    let mut out_lbls = Vec::with_capacity(batch_lbls.len() + free_a_lbls.len() + free_b_lbls.len());
    let mut out_shape = Vec::with_capacity(out_lbls.capacity());
    for &lbl in &batch_lbls {
        out_lbls.push(lbl);
        out_shape.push(a.shape()[la.iter().position(|x| x == &lbl).unwrap()]);
    }
    for &lbl in &free_a_lbls {
        out_lbls.push(lbl);
        out_shape.push(a.shape()[la.iter().position(|x| x == &lbl).unwrap()]);
    }
    for &lbl in &free_b_lbls {
        out_lbls.push(lbl);
        out_shape.push(b.shape()[lb.iter().position(|x| x == &lbl).unwrap()]);
    }
    if out_shape.len() > MAX_NDIM {
        return Err(Error::TooManyDims(out_shape.len()));
    }
    if batch_sz == 0 || m == 0 || n == 0 || k == 0 {
        return Ok((Array::zeros(a.dtype(), &out_shape, Order::C)?, out_lbls));
    }

    let fa = reshape_c(&pa, &[batch_sz, m, k])?;
    let fb = reshape_c(&pb, &[batch_sz, k, n])?;
    let flat_out = matmul(&fa, &fb)?;
    Ok((reshape_c(&flat_out, &out_shape)?, out_lbls))
}

/// Evaluates an Einstein summation given a pre-parsed [`EinsumSpec`].
pub fn einsum_with_spec(
    spec: &EinsumSpec,
    operands: &[&Array],
    optimize: EinsumOptimize,
    order: CopyOrder,
    dtype_override: Option<DType>,
    casting: Casting,
) -> Result<Array> {
    if operands.len() != spec.inputs.len() {
        return Err(Error::ShapeMismatch);
    }
    let n_out = spec.output.len();
    if n_out > MAX_NDIM {
        return Err(Error::TooManyDims(n_out));
    }

    let dtypes: Vec<DType> = operands.iter().map(|a| a.dtype()).collect();
    let common_dtype = common_product_dtype(&dtypes)?;
    let target_dtype = match dtype_override {
        Some(dt) => {
            ensure_numeric(dt)?;
            if !can_cast(common_dtype, dt, casting) {
                return Err(Error::CastError {
                    from: common_dtype,
                    to: dt,
                });
            }
            dt
        }
        None => common_dtype,
    };

    let path = kernel_einsum_path(spec, optimize);
    let mut active: Vec<(Array, Vec<usize>)> = Vec::with_capacity(operands.len());
    for (&op, labels) in operands.iter().zip(&spec.inputs) {
        let casted = cast_array(op, target_dtype)?;
        active.push(collapse_single_operand(&casted, labels, &spec.dim_sizes)?);
    }

    for step in &path.steps {
        let mut at = step.clone();
        at.sort_unstable_by(|a, b| b.cmp(a));
        let mut group: Vec<_> = at.iter().map(|&i| active.remove(i)).collect();
        group.reverse();
        while group.len() > 1 {
            let b = group.remove(1);
            let a = group.remove(0);
            let mut keep: BTreeSet<usize> = active
                .iter()
                .chain(&group)
                .flat_map(|x| x.1.iter().copied())
                .collect();
            keep.extend(&spec.output);
            group.insert(0, contract_pair_arrays(a, b, &keep)?);
        }
        active.extend(group);
    }

    let (arr, labels) = active.pop().expect("non-empty operands");
    let keep: BTreeSet<usize> = spec.output.iter().copied().collect();
    let (summed, kept_lbls) = sum_unused_labels(arr, &labels, &keep)?;
    let perm: Vec<usize> = spec
        .output
        .iter()
        .map(|l| kept_lbls.iter().position(|x| x == l).unwrap())
        .collect();
    let permuted = summed.permute(&perm)?;

    let out = match order {
        CopyOrder::C => permuted.copy(Order::C),
        CopyOrder::F => permuted.copy(Order::F),
        CopyOrder::A => {
            if operands.iter().all(|o| o.is_f_contiguous())
                && !operands.iter().all(|o| o.is_c_contiguous())
            {
                permuted.copy(Order::F)
            } else {
                permuted.copy(Order::C)
            }
        }
        CopyOrder::K => {
            if n_out <= 1 {
                permuted.copy(Order::C)
            } else {
                let axes = einsum_keep_order(spec, operands);
                if axes.len() == n_out && !axes.is_sorted() {
                    let laid = permuted.permute(&axes)?.copy(Order::C);
                    let mut back = vec![0usize; n_out];
                    for (i, &ax) in axes.iter().enumerate() {
                        back[ax] = i;
                    }
                    laid.permute(&back)?
                } else {
                    permuted.copy(Order::C)
                }
            }
        }
    };
    Ok(out)
}

/// `numpy.einsum`: evaluates Einstein summation from a subscript string over `operands`.
pub fn einsum(
    subscripts: &str,
    operands: &[&Array],
    optimize: EinsumOptimize,
    order: CopyOrder,
    dtype_override: Option<DType>,
    casting: Casting,
) -> Result<Array> {
    let shapes: Vec<&[usize]> = operands.iter().map(|a| a.shape()).collect();
    let spec = parse_subscripts(subscripts, &shapes)?;
    einsum_with_spec(&spec, operands, optimize, order, dtype_override, casting)
}

// ============================================================================
// Norms, Rank, Powers, Diagonal, Trace
// ============================================================================

fn real_scalar_to_array(val: f64, dt: DType, shape: &[usize], data: Vec<f64>) -> Result<Array> {
    let _ = val;
    if dt == DType::F32 {
        let v: Vec<f32> = data.into_iter().map(|x| x as f32).collect();
        Array::from_vec(v, shape)
    } else {
        Array::from_vec(data, shape)
    }
}

/// `numpy.linalg.vector_norm`: vector norm along `axes` (`None` => all axes).
pub fn vector_norm(x: &Array, axes: Option<&[isize]>, keepdims: bool, ord: f64) -> Result<Array> {
    if ord.is_nan() {
        return Err(Error::InvalidValue);
    }
    let (work_dt, real_dt) = linalg_float_dtype(&[x])?;
    let nd = x.ndim();
    let axes_resolved: Dims = match axes {
        Some(ax) => normalize_axes(ax, nd)?,
        None => Dims::try_from_slice(&(0..nd).collect::<Vec<_>>())?,
    };
    let mut reduced = vec![false; nd];
    for &ax in axes_resolved.iter() {
        reduced[ax] = true;
    }
    let kept: Vec<usize> = (0..nd).filter(|&i| !reduced[i]).collect();
    let mut out_shape: Vec<usize> = kept.iter().map(|&i| x.shape()[i]).collect();
    let red_count: usize = axes_resolved.iter().map(|&i| x.shape()[i]).product();
    if red_count == 0 && (ord == f64::NEG_INFINITY || (ord < 0.0 && ord.is_finite())) {
        return Err(Error::Empty);
    }
    let final_shape = if keepdims {
        (0..nd)
            .map(|i| if reduced[i] { 1 } else { x.shape()[i] })
            .collect()
    } else {
        out_shape.clone()
    };
    if final_shape.contains(&0) {
        return Array::zeros(real_dt, &final_shape, Order::C);
    }

    let mut perm = kept;
    perm.extend_from_slice(&axes_resolved);
    let xc = cast_array(&x.permute(&perm)?, work_dt)?;
    let xc = c_copy_if_needed(&xc);
    let out_count: usize = out_shape.iter().product();
    let mut out_vals = Vec::with_capacity(out_count);

    let eval_slice = |mags: &[f64]| -> Result<f64> {
        if mags.is_empty() {
            return Ok(0.0);
        }
        if ord == 2.0 {
            // Two-pass scaled sum of squares avoids overflow/underflow.
            let scale = mags.iter().copied().fold(0.0, f64::max);
            if scale == 0.0 {
                return Ok(0.0);
            }
            if !scale.is_finite() {
                return Ok(scale);
            }
            let ssq: f64 = mags.iter().map(|&m| (m / scale) * (m / scale)).sum();
            Ok(scale * ssq.sqrt())
        } else if ord == 1.0 {
            Ok(mags.iter().sum())
        } else if ord == 0.0 {
            Ok(mags.iter().filter(|&&m| m != 0.0).count() as f64)
        } else if ord == f64::INFINITY {
            Ok(mags.iter().copied().fold(0.0, f64::max))
        } else if ord == f64::NEG_INFINITY {
            Ok(mags.iter().copied().fold(f64::INFINITY, f64::min))
        } else {
            if ord < 0.0 && mags.contains(&0.0) {
                return Err(Error::InvalidValue);
            }
            Ok(mags
                .iter()
                .map(|&m| m.powf(ord))
                .sum::<f64>()
                .powf(1.0 / ord))
        }
    };

    let mut mags = vec![0.0f64; red_count];
    match work_dt {
        DType::F32 => {
            let s = xc.as_slice::<f32>().expect("C-contiguous");
            for b in 0..out_count {
                if red_count > 0 {
                    for (dst, &v) in mags.iter_mut().zip(&s[b * red_count..(b + 1) * red_count]) {
                        *dst = (v as f64).abs();
                    }
                    out_vals.push(eval_slice(&mags)?);
                } else {
                    out_vals.push(0.0);
                }
            }
        }
        DType::F64 => {
            let s = xc.as_slice::<f64>().expect("C-contiguous");
            for b in 0..out_count {
                if red_count > 0 {
                    for (dst, &v) in mags.iter_mut().zip(&s[b * red_count..(b + 1) * red_count]) {
                        *dst = v.abs();
                    }
                    out_vals.push(eval_slice(&mags)?);
                } else {
                    out_vals.push(0.0);
                }
            }
        }
        DType::C64 => {
            let s = xc.as_slice::<Complex<f32>>().expect("C-contiguous");
            for b in 0..out_count {
                if red_count > 0 {
                    for (dst, &z) in mags.iter_mut().zip(&s[b * red_count..(b + 1) * red_count]) {
                        *dst = (z.re as f64).hypot(z.im as f64);
                    }
                    out_vals.push(eval_slice(&mags)?);
                } else {
                    out_vals.push(0.0);
                }
            }
        }
        DType::C128 => {
            let s = xc.as_slice::<Complex<f64>>().expect("C-contiguous");
            for b in 0..out_count {
                if red_count > 0 {
                    for (dst, &z) in mags.iter_mut().zip(&s[b * red_count..(b + 1) * red_count]) {
                        *dst = z.re.hypot(z.im);
                    }
                    out_vals.push(eval_slice(&mags)?);
                } else {
                    out_vals.push(0.0);
                }
            }
        }
        _ => unreachable!(),
    }
    let _ = &mut out_shape;
    real_scalar_to_array(0.0, real_dt, &final_shape, out_vals)
}

/// `numpy.linalg.matrix_norm`: batched matrix norm over the last two axes.
pub fn matrix_norm(x: &Array, ord: MatrixNormOrd, keepdims: bool) -> Result<Array> {
    let nd = x.ndim();
    if nd < 2 {
        return Err(Error::ShapeMismatch);
    }
    let (work_dt, real_dt) = linalg_float_dtype(&[x])?;
    let (m, n) = (x.shape()[nd - 2], x.shape()[nd - 1]);
    let batch = &x.shape()[..nd - 2];
    let mut out_shape = batch.to_vec();
    if keepdims {
        out_shape.extend([1, 1]);
    }
    let empty_min = matches!(
        (ord, m, n),
        (MatrixNormOrd::Neg1, _, 0)
            | (MatrixNormOrd::NegInf, 0, _)
            | (MatrixNormOrd::Neg2, 0, _)
            | (MatrixNormOrd::Neg2, _, 0)
    );
    if empty_min && !batch.contains(&0) {
        return Err(Error::Empty);
    }
    if batch.contains(&0) {
        return Array::zeros(real_dt, &out_shape, Order::C);
    }
    let batch_count: usize = batch.iter().product();
    if m == 0 || n == 0 {
        return Array::zeros(real_dt, &out_shape, Order::C);
    }

    if matches!(
        ord,
        MatrixNormOrd::Nuc | MatrixNormOrd::P2 | MatrixNormOrd::Neg2
    ) {
        let sv = svdvals(x)?;
        let k = m.min(n);
        let sv64 = cast_array(&sv, DType::F64)?;
        let slice = sv64.as_slice::<f64>().expect("C-contiguous");
        let mut vals = Vec::with_capacity(batch_count);
        for b in 0..batch_count {
            let s = &slice[b * k..(b + 1) * k];
            vals.push(match ord {
                MatrixNormOrd::Nuc => s.iter().sum(),
                MatrixNormOrd::P2 => s.first().copied().unwrap_or(0.0),
                MatrixNormOrd::Neg2 => s.last().copied().unwrap_or(0.0),
                _ => unreachable!(),
            });
        }
        return real_scalar_to_array(0.0, real_dt, &out_shape, vals);
    }

    let xc = c_copy_if_needed(&cast_array(x, work_dt)?);
    let mat_len = m * n;
    let mut vals = Vec::with_capacity(batch_count);
    let mag_at = |slice_f32: Option<&[f32]>,
                  slice_f64: Option<&[f64]>,
                  slice_c64: Option<&[Complex<f32>]>,
                  slice_c128: Option<&[Complex<f64>]>,
                  idx: usize|
     -> f64 {
        if let Some(s) = slice_f32 {
            (s[idx] as f64).abs()
        } else if let Some(s) = slice_f64 {
            s[idx].abs()
        } else if let Some(s) = slice_c64 {
            (s[idx].re as f64).hypot(s[idx].im as f64)
        } else {
            let z = slice_c128.unwrap()[idx];
            z.re.hypot(z.im)
        }
    };
    let s32 = xc.as_slice::<f32>();
    let s64 = xc.as_slice::<f64>();
    let sc64 = xc.as_slice::<Complex<f32>>();
    let sc128 = xc.as_slice::<Complex<f64>>();

    for b in 0..batch_count {
        let base = b * mat_len;
        let val = match ord {
            MatrixNormOrd::Fro => {
                let mut scale = 0.0f64;
                for idx in base..base + mat_len {
                    scale = scale.max(mag_at(s32, s64, sc64, sc128, idx));
                }
                if scale == 0.0 || !scale.is_finite() {
                    scale
                } else {
                    let ssq: f64 = (base..base + mat_len)
                        .map(|idx| {
                            let r = mag_at(s32, s64, sc64, sc128, idx) / scale;
                            r * r
                        })
                        .sum();
                    scale * ssq.sqrt()
                }
            }
            MatrixNormOrd::P1 => (0..n)
                .map(|j| {
                    (0..m)
                        .map(|i| mag_at(s32, s64, sc64, sc128, base + i * n + j))
                        .sum::<f64>()
                })
                .fold(0.0, f64::max),
            MatrixNormOrd::Neg1 => (0..n)
                .map(|j| {
                    (0..m)
                        .map(|i| mag_at(s32, s64, sc64, sc128, base + i * n + j))
                        .sum::<f64>()
                })
                .fold(f64::INFINITY, f64::min),
            MatrixNormOrd::Inf => (0..m)
                .map(|i| {
                    (0..n)
                        .map(|j| mag_at(s32, s64, sc64, sc128, base + i * n + j))
                        .sum::<f64>()
                })
                .fold(0.0, f64::max),
            MatrixNormOrd::NegInf => (0..m)
                .map(|i| {
                    (0..n)
                        .map(|j| mag_at(s32, s64, sc64, sc128, base + i * n + j))
                        .sum::<f64>()
                })
                .fold(f64::INFINITY, f64::min),
            _ => unreachable!(),
        };
        vals.push(val);
    }
    real_scalar_to_array(0.0, real_dt, &out_shape, vals)
}

fn to_matrix_norm_ord(ord: NormOrd) -> Result<MatrixNormOrd> {
    match ord {
        NormOrd::Fro => Ok(MatrixNormOrd::Fro),
        NormOrd::Nuc => Ok(MatrixNormOrd::Nuc),
        NormOrd::P(1.0) => Ok(MatrixNormOrd::P1),
        NormOrd::P(-1.0) => Ok(MatrixNormOrd::Neg1),
        NormOrd::P(2.0) => Ok(MatrixNormOrd::P2),
        NormOrd::P(-2.0) => Ok(MatrixNormOrd::Neg2),
        NormOrd::P(p) if p == f64::INFINITY => Ok(MatrixNormOrd::Inf),
        NormOrd::P(p) if p == f64::NEG_INFINITY => Ok(MatrixNormOrd::NegInf),
        NormOrd::P(_) => Err(Error::InvalidValue),
    }
}

/// `numpy.linalg.norm`: unified vector and matrix norm.
pub fn norm(
    x: &Array,
    ord: Option<NormOrd>,
    axis: Option<&[isize]>,
    keepdims: bool,
) -> Result<Array> {
    ensure_numeric(x.dtype())?;
    match axis {
        None => match ord {
            None => vector_norm(x, None, keepdims, 2.0),
            Some(o) => match x.ndim() {
                1 => match o {
                    NormOrd::P(p) => vector_norm(x, None, keepdims, p),
                    NormOrd::Fro | NormOrd::Nuc => Err(Error::InvalidValue),
                },
                2 => matrix_norm(x, to_matrix_norm_ord(o)?, keepdims),
                _ => Err(Error::InvalidValue),
            },
        },
        Some([ax]) => {
            let p = match ord {
                None => 2.0,
                Some(NormOrd::P(p)) => p,
                Some(NormOrd::Fro | NormOrd::Nuc) => return Err(Error::InvalidValue),
            };
            vector_norm(x, Some(&[*ax]), keepdims, p)
        }
        Some([ax1, ax2]) => {
            let axes = normalize_axes(&[*ax1, *ax2], x.ndim())?;
            let (r1, r2) = (axes[0], axes[1]);
            let m_ord = match ord {
                None => MatrixNormOrd::Fro,
                Some(o) => to_matrix_norm_ord(o)?,
            };
            let mut perm: Vec<usize> = (0..x.ndim()).filter(|&i| i != r1 && i != r2).collect();
            perm.push(r1);
            perm.push(r2);
            let res = matrix_norm(&x.permute(&perm)?, m_ord, false)?;
            if !keepdims {
                return Ok(res);
            }
            let mut kshape = Vec::with_capacity(x.ndim());
            let mut j = 0usize;
            for i in 0..x.ndim() {
                if i == r1 || i == r2 {
                    kshape.push(1);
                } else {
                    kshape.push(res.shape()[j]);
                    j += 1;
                }
            }
            reshape_c(&res, &kshape)
        }
        Some(_) => Err(Error::InvalidValue),
    }
}

/// `numpy.linalg.cond`: condition number of a matrix (or stack of matrices).
pub fn cond(x: &Array, p: Option<MatrixNormOrd>) -> Result<Array> {
    let nd = x.ndim();
    if nd < 2 {
        return Err(Error::ShapeMismatch);
    }
    let (work_dt, real_dt) = linalg_float_dtype(&[x])?;
    let (m, n) = (x.shape()[nd - 2], x.shape()[nd - 1]);
    let ord = p.unwrap_or(MatrixNormOrd::P2);
    if !matches!(ord, MatrixNormOrd::P2 | MatrixNormOrd::Neg2) && m != n {
        return Err(Error::ShapeMismatch);
    }
    let batch = &x.shape()[..nd - 2];
    if batch.contains(&0) {
        return Array::zeros(real_dt, batch, Order::C);
    }
    if m == 0 || n == 0 {
        return Err(Error::Empty);
    }
    let batch_count: usize = batch.iter().product();
    let work_x = cast_array(x, work_dt)?;
    let _ = work_x;

    match ord {
        MatrixNormOrd::P2 | MatrixNormOrd::Neg2 => {
            let sv = svdvals(x)?;
            let sv64 = cast_array(&sv, DType::F64)?;
            let slice = sv64.as_slice::<f64>().expect("C-contiguous");
            let k = m.min(n);
            let mut vals = Vec::with_capacity(batch_count);
            for b in 0..batch_count {
                let s = &slice[b * k..(b + 1) * k];
                let (s_max, s_min) = (s[0], s[k - 1]);
                let val = if ord == MatrixNormOrd::P2 {
                    if s_min == 0.0 {
                        f64::INFINITY
                    } else {
                        s_max / s_min
                    }
                } else if s_max == 0.0 {
                    f64::INFINITY
                } else {
                    s_min / s_max
                };
                vals.push(val);
            }
            real_scalar_to_array(0.0, real_dt, batch, vals)
        }
        other => {
            // Evaluate per-matrix so singular elements in a batch produce `inf` without aborting the batch.
            let n1 = matrix_norm(x, other, false)?;
            let n1_64 = cast_array(&n1, DType::F64)?;
            let n1_s = n1_64.as_slice::<f64>().expect("C-contiguous");
            let xc = c_copy_if_needed(&cast_array(x, work_dt)?);
            let mat_len = m * n;
            let mut vals = Vec::with_capacity(batch_count);
            for b in 0..batch_count {
                let sub = if work_dt.is_complex() {
                    let s = xc.as_slice::<Complex<f64>>();
                    if let Some(s) = s {
                        Array::from_vec(s[b * mat_len..(b + 1) * mat_len].to_vec(), &[m, n])?
                    } else {
                        let s32 = xc.as_slice::<Complex<f32>>().unwrap();
                        Array::from_vec(s32[b * mat_len..(b + 1) * mat_len].to_vec(), &[m, n])?
                    }
                } else if work_dt == DType::F32 {
                    let s32 = xc.as_slice::<f32>().unwrap();
                    Array::from_vec(s32[b * mat_len..(b + 1) * mat_len].to_vec(), &[m, n])?
                } else {
                    let s64 = xc.as_slice::<f64>().unwrap();
                    Array::from_vec(s64[b * mat_len..(b + 1) * mat_len].to_vec(), &[m, n])?
                };
                let val = match inv(&sub) {
                    Ok(a_inv) => {
                        let n2 = cast_array(&matrix_norm(&a_inv, other, false)?, DType::F64)?;
                        n1_s[b] * n2.as_slice::<f64>().unwrap()[0]
                    }
                    Err(Error::Singular) => f64::INFINITY,
                    Err(e) => return Err(e),
                };
                vals.push(val);
            }
            real_scalar_to_array(0.0, real_dt, batch, vals)
        }
    }
}

fn identity_stack(dtype: DType, batch: &[usize], m: usize) -> Result<Array> {
    let mut shape = batch.to_vec();
    shape.extend([m, m]);
    let out = Array::zeros(dtype, &shape, Order::C)?;
    if out.is_empty() {
        return Ok(out);
    }
    let batch_count: usize = batch.iter().product();
    let one = Scalar::one(dtype)?;
    let mat_len = m * m;
    let total_elems = batch_count * mat_len;
    let mut coord = vec![0usize; shape.len()];
    for b in 0..batch_count {
        let mut rem = b;
        for d in (0..batch.len()).rev() {
            coord[d] = rem % batch[d];
            rem /= batch[d];
        }
        for i in 0..m {
            coord[batch.len()] = i;
            coord[batch.len() + 1] = i;
            out.set_scalar(&coord, one)?;
        }
    }
    let _ = total_elems;
    Ok(out)
}

/// `numpy.linalg.matrix_power`: raises a square matrix (or stack) to integer power `n`.
pub fn matrix_power(a: &Array, n: i64) -> Result<Array> {
    ensure_numeric(a.dtype())?;
    let nd = a.ndim();
    if nd < 2 || a.shape()[nd - 2] != a.shape()[nd - 1] {
        return Err(Error::ShapeMismatch);
    }
    let m = a.shape()[nd - 1];
    let batch = &a.shape()[..nd - 2];

    let (mut base, mut exp) = if n < 0 {
        (inv(a)?, n.unsigned_abs())
    } else {
        (a.clone(), n as u64)
    };
    if exp == 0 {
        return identity_stack(base.dtype(), batch, m);
    }
    if exp == 1 {
        return Ok(c_copy_if_needed(&base));
    }
    let mut acc: Option<Array> = None;
    while exp > 0 {
        if exp & 1 == 1 {
            acc = Some(match acc {
                None => base.clone(),
                Some(prev) => matmul(&prev, &base)?,
            });
        }
        exp >>= 1;
        if exp > 0 {
            base = matmul(&base, &base)?;
        }
    }
    Ok(acc.unwrap())
}

/// `numpy.linalg.matrix_rank`: numerical rank using SVD (or EVD when `hermitian = true`).
pub fn matrix_rank(a: &Array, tol: Option<f64>, hermitian: bool) -> Result<Array> {
    if let Some(t) = tol
        && (t.is_nan() || t < 0.0)
    {
        return Err(Error::InvalidValue);
    }
    let (work_dt, real_dt) = linalg_float_dtype(&[a])?;
    let _ = work_dt;
    let nd = a.ndim();
    if nd < 2 {
        let mut any_nz = false;
        let f = cast_array(
            a,
            if work_dt.is_complex() {
                DType::C128
            } else {
                DType::F64
            },
        )?;
        if f.dtype().is_complex() {
            f.for_each_strided::<Complex<f64>>(|z| {
                if z.re != 0.0 || z.im != 0.0 {
                    any_nz = true;
                }
            })?;
        } else {
            f.for_each_strided::<f64>(|x| {
                if x != 0.0 {
                    any_nz = true;
                }
            })?;
        }
        return make_intp_array(vec![usize::from(any_nz)], &[]);
    }

    let (m, n) = (a.shape()[nd - 2], a.shape()[nd - 1]);
    if hermitian && m != n {
        return Err(Error::ShapeMismatch);
    }
    let batch = &a.shape()[..nd - 2];
    if batch.contains(&0) {
        return Array::zeros(INTP, batch, Order::C);
    }
    let batch_count: usize = batch.iter().product();
    let k = m.min(n);
    if k == 0 {
        return Array::zeros(INTP, batch, Order::C);
    }

    let vals = if hermitian {
        eigvalsh(a, false)?
    } else {
        svdvals(a)?
    };
    let vals64 = cast_array(&vals, DType::F64)?;
    let slice = vals64.as_slice::<f64>().expect("C-contiguous");
    let side = m.max(n) as f64;
    let eps = if real_dt == DType::F32 {
        f32::EPSILON as f64
    } else {
        f64::EPSILON
    };

    let mut ranks = Vec::with_capacity(batch_count);
    for b in 0..batch_count {
        let s = &slice[b * k..(b + 1) * k];
        let max_s = s.iter().map(|x| x.abs()).fold(0.0, f64::max);
        let cutoff = tol.unwrap_or(max_s * side * eps);
        let r = s.iter().filter(|&&x| x.abs() > cutoff).count();
        ranks.push(r);
    }
    make_intp_array(ranks, batch)
}

/// `numpy.diagonal`: read-only zero-copy view of the diagonal along `(ax1, ax2)` with `offset`.
pub fn diagonal(a: &Array, offset: isize, ax1: isize, ax2: isize) -> Result<Array> {
    let nd = a.ndim();
    let r1 = resolve_axis(ax1, nd)?;
    let r2 = resolve_axis(ax2, nd)?;
    let (nshape, nstrides, byte_off) =
        diagonal_layout(a.shape(), a.strides(), offset, r1, r2).ok_or(Error::ShapeMismatch)?;
    let mut view = a.view(byte_off, &nshape, &nstrides)?;
    view.set_read_only();
    Ok(view)
}

/// `numpy.trace`: sum along diagonals over `(ax1, ax2)` with `offset`.
pub fn trace(
    a: &Array,
    offset: isize,
    ax1: isize,
    ax2: isize,
    dtype: Option<DType>,
) -> Result<Array> {
    ensure_numeric(a.dtype())?;
    let diag = diagonal(a, offset, ax1, ax2)?;
    let default_dt = match a.dtype() {
        DType::Bool | DType::I8 | DType::I16 | DType::I32 | DType::I64 => DType::I64,
        DType::U8 | DType::U16 | DType::U32 | DType::U64 => DType::U64,
        other => other,
    };
    let out_dt = dtype.unwrap_or(default_dt);
    ensure_numeric(out_dt)?;

    let acc_dt = if out_dt.is_complex() || out_dt.is_float() {
        out_dt
    } else if matches!(
        a.dtype(),
        DType::Bool | DType::U8 | DType::U16 | DType::U32 | DType::U64
    ) && !matches!(out_dt, DType::I8 | DType::I16 | DType::I32 | DType::I64)
    {
        DType::U64
    } else {
        DType::I64
    };
    let casted = cast_array(&diag, acc_dt)?;
    let summed = sum_axes(&casted, &[casted.ndim() - 1])?;
    cast_array(&summed, out_dt)
}

// ============================================================================
// Linear Solvers & Decompositions (`f64` and `faer::c64`, batched up to 64D)
// ============================================================================

fn times_pow2_f64(mut x: f64, mut e: i32) -> f64 {
    while e.abs() > 1000 {
        let step = 1000 * e.signum();
        x *= 2f64.powi(step);
        e -= step;
    }
    x * 2f64.powi(e)
}

trait SolverScalar: faer::traits::ComplexField + Copy + std::ops::MulAssign + 'static {
    fn from_real(x: f64) -> Self;
    fn abs_val(self) -> f64;
    fn scale_pow2(self, e: i32) -> Self;
    fn real_part(self) -> f64;
    fn imag_part(self) -> f64;
    fn from_re_im(re: f64, im: f64) -> Self;
    fn is_finite_val(self) -> bool;
    fn conj_val(self) -> Self;
    fn div_real(self, r: f64) -> Self;
    fn unit_phase(self) -> Self;
    fn eigen_from_mat(m: &Mat<Self>) -> Result<(Vec<c64>, Mat<c64>)>;
    fn eigenvalues_from_mat(m: &Mat<Self>) -> Result<Vec<c64>>;
    fn self_adjoint_eigenvalues_lower(m: &Mat<Self>) -> Result<Vec<f64>>;
    fn singular_values_from_mat(m: &Mat<Self>) -> Result<Vec<f64>>;
}

impl SolverScalar for f64 {
    fn from_real(x: f64) -> Self {
        x
    }
    fn abs_val(self) -> f64 {
        self.abs()
    }
    fn scale_pow2(self, e: i32) -> Self {
        times_pow2_f64(self, e)
    }
    fn real_part(self) -> f64 {
        self
    }
    fn imag_part(self) -> f64 {
        0.0
    }
    fn from_re_im(re: f64, _im: f64) -> Self {
        re
    }
    fn is_finite_val(self) -> bool {
        self.is_finite()
    }
    fn conj_val(self) -> Self {
        self
    }
    fn div_real(self, r: f64) -> Self {
        self / r
    }
    fn unit_phase(self) -> Self {
        if self > 0.0 {
            1.0
        } else if self < 0.0 {
            -1.0
        } else {
            0.0
        }
    }
    fn eigen_from_mat(m: &Mat<Self>) -> Result<(Vec<c64>, Mat<c64>)> {
        let evd = m.as_ref().eigen().map_err(|_| Error::NoConvergence)?;
        let vals = evd.S().column_vector().iter().copied().collect();
        let vecs = evd.U().to_owned();
        Ok((vals, vecs))
    }
    fn eigenvalues_from_mat(m: &Mat<Self>) -> Result<Vec<c64>> {
        m.as_ref().eigenvalues().map_err(|_| Error::NoConvergence)
    }
    fn self_adjoint_eigenvalues_lower(m: &Mat<Self>) -> Result<Vec<f64>> {
        m.as_ref()
            .self_adjoint_eigenvalues(Side::Lower)
            .map_err(|_| Error::NoConvergence)
    }
    fn singular_values_from_mat(m: &Mat<Self>) -> Result<Vec<f64>> {
        m.as_ref()
            .singular_values()
            .map_err(|_| Error::NoConvergence)
    }
}

impl SolverScalar for c64 {
    fn from_real(x: f64) -> Self {
        c64::new(x, 0.0)
    }
    fn abs_val(self) -> f64 {
        self.re.hypot(self.im)
    }
    fn scale_pow2(self, e: i32) -> Self {
        c64::new(times_pow2_f64(self.re, e), times_pow2_f64(self.im, e))
    }
    fn real_part(self) -> f64 {
        self.re
    }
    fn imag_part(self) -> f64 {
        self.im
    }
    fn from_re_im(re: f64, im: f64) -> Self {
        c64::new(re, im)
    }
    fn is_finite_val(self) -> bool {
        self.re.is_finite() && self.im.is_finite()
    }
    fn conj_val(self) -> Self {
        self.conj()
    }
    fn div_real(self, r: f64) -> Self {
        c64::new(self.re / r, self.im / r)
    }
    fn unit_phase(self) -> Self {
        let mag = self.abs_val();
        if mag == 0.0 {
            c64::new(0.0, 0.0)
        } else {
            self.div_real(mag)
        }
    }
    fn eigen_from_mat(m: &Mat<Self>) -> Result<(Vec<c64>, Mat<c64>)> {
        let evd = m.as_ref().eigen().map_err(|_| Error::NoConvergence)?;
        let vals = evd.S().column_vector().iter().copied().collect();
        let vecs = evd.U().to_owned();
        Ok((vals, vecs))
    }
    fn eigenvalues_from_mat(m: &Mat<Self>) -> Result<Vec<c64>> {
        m.as_ref().eigenvalues().map_err(|_| Error::NoConvergence)
    }
    fn self_adjoint_eigenvalues_lower(m: &Mat<Self>) -> Result<Vec<f64>> {
        m.as_ref()
            .self_adjoint_eigenvalues(Side::Lower)
            .map_err(|_| Error::NoConvergence)
    }
    fn singular_values_from_mat(m: &Mat<Self>) -> Result<Vec<f64>> {
        m.as_ref()
            .singular_values()
            .map_err(|_| Error::NoConvergence)
    }
}

fn balanced_mat<T: SolverScalar>(a: Mat<T>) -> (Mat<T>, i32) {
    let mut big = 0.0f64;
    for j in 0..a.ncols() {
        for i in 0..a.nrows() {
            big = big.max(a[(i, j)].abs_val());
        }
    }
    if big == 0.0 || (2f64.powi(-400)..2f64.powi(400)).contains(&big) {
        return (a, 0);
    }
    let e = big.log2().round() as i32;
    (
        Mat::from_fn(a.nrows(), a.ncols(), |i, j| a[(i, j)].scale_pow2(-e)),
        e,
    )
}

fn fits_real_dtype(dt: DType, vals: &[f64], allow_inf: bool) -> bool {
    vals.iter().all(|&x| {
        if x.is_nan() {
            return false;
        }
        if !allow_inf && !x.is_finite() {
            return false;
        }
        dt == DType::F64 || !x.is_finite() || (x as f32).is_finite()
    })
}

fn load_solver_vec<T: SolverScalar>(a: &Array, target_work_dt: DType) -> Result<Vec<T>> {
    let c = c_copy_if_needed(&cast_array(a, target_work_dt)?);
    if target_work_dt == DType::C128 {
        let s = array_to_c_vec::<Complex<f64>>(&c)?;
        let out: Vec<T> = s.into_iter().map(|z| T::from_re_im(z.re, z.im)).collect();
        if out.iter().any(|x| !x.is_finite_val()) {
            return Err(Error::InvalidValue);
        }
        Ok(out)
    } else {
        let s = array_to_c_vec::<f64>(&c)?;
        let out: Vec<T> = s.into_iter().map(T::from_real).collect();
        if out.iter().any(|x| !x.is_finite_val()) {
            return Err(Error::InvalidValue);
        }
        Ok(out)
    }
}

fn store_solver_vec<T: SolverScalar>(
    data: Vec<T>,
    shape: &[usize],
    out_dt: DType,
    allow_inf: bool,
) -> Result<Array> {
    match out_dt {
        DType::F32 => {
            let mut v = Vec::with_capacity(data.len());
            for x in data {
                let r = x.real_part();
                if r.is_nan()
                    || (!allow_inf && !r.is_finite())
                    || (r.is_finite() && !(r as f32).is_finite())
                {
                    return Err(Error::InvalidValue);
                }
                v.push(r as f32);
            }
            Array::from_vec(v, shape)
        }
        DType::F64 => {
            let mut v = Vec::with_capacity(data.len());
            for x in data {
                let r = x.real_part();
                if r.is_nan() || (!allow_inf && !r.is_finite()) {
                    return Err(Error::InvalidValue);
                }
                v.push(r);
            }
            Array::from_vec(v, shape)
        }
        DType::C64 => {
            let mut v = Vec::with_capacity(data.len());
            for x in data {
                let (r, i) = (x.real_part(), x.imag_part());
                if r.is_nan()
                    || i.is_nan()
                    || (!allow_inf && (!r.is_finite() || !i.is_finite()))
                    || (r.is_finite() && !(r as f32).is_finite())
                    || (i.is_finite() && !(i as f32).is_finite())
                {
                    return Err(Error::InvalidValue);
                }
                v.push(Complex::new(r as f32, i as f32));
            }
            Array::from_vec(v, shape)
        }
        DType::C128 => {
            let mut v = Vec::with_capacity(data.len());
            for x in data {
                let (r, i) = (x.real_part(), x.imag_part());
                if r.is_nan() || i.is_nan() || (!allow_inf && (!r.is_finite() || !i.is_finite())) {
                    return Err(Error::InvalidValue);
                }
                v.push(Complex::new(r, i));
            }
            Array::from_vec(v, shape)
        }
        _ => Err(Error::InvalidValue),
    }
}

fn store_real_vec(
    data: Vec<f64>,
    shape: &[usize],
    real_dt: DType,
    allow_inf: bool,
) -> Result<Array> {
    if !fits_real_dtype(real_dt, &data, allow_inf) {
        return Err(Error::InvalidValue);
    }
    if real_dt == DType::F32 {
        let v: Vec<f32> = data.into_iter().map(|x| x as f32).collect();
        Array::from_vec(v, shape)
    } else {
        Array::from_vec(data, shape)
    }
}

fn mat_from_row_major<T: SolverScalar>(slice: &[T], m: usize, n: usize) -> Mat<T> {
    Mat::from_fn(m, n, |i, j| slice[i * n + j])
}

fn push_mat_row_major<T: SolverScalar>(out: &mut Vec<T>, m: faer::MatRef<'_, T>) {
    for i in 0..m.nrows() {
        for j in 0..m.ncols() {
            out.push(m[(i, j)]);
        }
    }
}

fn push_adjoint_row_major<T: SolverScalar>(out: &mut Vec<T>, m: faer::MatRef<'_, T>) {
    for j in 0..m.ncols() {
        for i in 0..m.nrows() {
            out.push(m[(i, j)].conj_val());
        }
    }
}

fn near_singular_lu<T: SolverScalar>(lu: &faer::linalg::solvers::PartialPivLu<T>) -> bool {
    let u = lu.U();
    let (low, high) = (0..u.nrows())
        .map(|i| u[(i, i)].abs_val())
        .fold((f64::INFINITY, 0.0f64), |(l, h), x| (l.min(x), h.max(x)));
    low <= u.nrows() as f64 * f64::EPSILON * high
}

fn solver_work_dtype(work_dt: DType) -> DType {
    if work_dt.is_complex() {
        DType::C128
    } else {
        DType::F64
    }
}

/// `numpy.linalg.solve`: solves `a @ x == b` with stacked N-D broadcasting.
pub fn solve(a: &Array, b: &Array) -> Result<Array> {
    let (work_dt, _) = linalg_float_dtype(&[a, b])?;
    if a.ndim() < 2 || b.ndim() < 1 {
        return Err(Error::ShapeMismatch);
    }
    let m = a.shape()[a.ndim() - 2];
    if a.shape()[a.ndim() - 1] != m {
        return Err(Error::ShapeMismatch);
    }

    // Distinguish 1D RHS `(m,)` vs >=2D batched RHS `(..., m, nrhs)`.
    let b_is_1d = b.ndim() == 1;
    let (b_m, nrhs, b_batch_slice) = if b_is_1d {
        (b.shape()[0], 1usize, &[][..])
    } else {
        let nb = b.ndim();
        (b.shape()[nb - 2], b.shape()[nb - 1], &b.shape()[..nb - 2])
    };
    if b_m != m {
        return Err(Error::ShapeMismatch);
    }
    let a_batch_slice = &a.shape()[..a.ndim() - 2];
    let batch = broadcast_shapes(a_batch_slice, b_batch_slice)?;

    let mut out_shape = batch.to_vec();
    out_shape.push(m);
    if !b_is_1d {
        out_shape.push(nrhs);
    }
    if out_shape.len() > MAX_NDIM {
        return Err(Error::TooManyDims(out_shape.len()));
    }
    if out_shape.contains(&0) {
        return Array::zeros(work_dt, &out_shape, Order::C);
    }

    let mut a_bshape = batch.to_vec();
    a_bshape.extend([m, m]);
    let mut b_bshape = batch.to_vec();
    b_bshape.push(m);
    if !b_is_1d {
        b_bshape.push(nrhs);
    }

    let a_b = a.broadcast_to(&a_bshape)?;
    let b_b = b.broadcast_to(&b_bshape)?;
    let batch_count: usize = batch.iter().product();
    let solver_dt = solver_work_dtype(work_dt);
    let big = batch_count * m * m >= 1 << 20;

    #[allow(clippy::too_many_arguments)]
    fn solve_impl<T: SolverScalar>(
        a_b: &Array,
        b_b: &Array,
        solver_dt: DType,
        batch_count: usize,
        m: usize,
        nrhs: usize,
        big: bool,
        out_shape: &[usize],
        work_dt: DType,
    ) -> Result<Array> {
        let va = load_solver_vec::<T>(a_b, solver_dt)?;
        let vb = load_solver_vec::<T>(b_b, solver_dt)?;
        let a_len = m * m;
        let b_len = m * nrhs;
        let out = unsafe {
            par::faer(big, || -> Result<Vec<T>> {
                let mut res = Vec::with_capacity(batch_count * b_len);
                for idx in 0..batch_count {
                    let am = mat_from_row_major(&va[idx * a_len..(idx + 1) * a_len], m, m);
                    let lu = am.as_ref().partial_piv_lu();
                    if near_singular_lu(&lu) {
                        return Err(Error::Singular);
                    }
                    let bm = mat_from_row_major(&vb[idx * b_len..(idx + 1) * b_len], m, nrhs);
                    let xm = Solve::solve(&lu, &bm);
                    push_mat_row_major(&mut res, xm.as_ref());
                }
                Ok(res)
            })
        }?;
        store_solver_vec(out, out_shape, work_dt, false)
    }

    if solver_dt == DType::C128 {
        solve_impl::<c64>(
            &a_b,
            &b_b,
            solver_dt,
            batch_count,
            m,
            nrhs,
            big,
            &out_shape,
            work_dt,
        )
    } else {
        solve_impl::<f64>(
            &a_b,
            &b_b,
            solver_dt,
            batch_count,
            m,
            nrhs,
            big,
            &out_shape,
            work_dt,
        )
    }
}

/// `numpy.linalg.inv`: matrix inverse of a square matrix (or stack).
pub fn inv(a: &Array) -> Result<Array> {
    let (work_dt, _) = linalg_float_dtype(&[a])?;
    let nd = a.ndim();
    if nd < 2 || a.shape()[nd - 2] != a.shape()[nd - 1] {
        return Err(Error::ShapeMismatch);
    }
    let m = a.shape()[nd - 1];
    if a.is_empty() {
        return Array::zeros(work_dt, a.shape(), Order::C);
    }
    let batch_count: usize = a.shape()[..nd - 2].iter().product();
    let solver_dt = solver_work_dtype(work_dt);
    let big = a.len() >= 1 << 20;

    fn inv_impl<T: SolverScalar>(
        a: &Array,
        solver_dt: DType,
        batch_count: usize,
        m: usize,
        big: bool,
        work_dt: DType,
    ) -> Result<Array> {
        let va = load_solver_vec::<T>(a, solver_dt)?;
        let a_len = m * m;
        let out = unsafe {
            par::faer(big, || -> Result<Vec<T>> {
                let mut res = Vec::with_capacity(batch_count * a_len);
                for idx in 0..batch_count {
                    let am = mat_from_row_major(&va[idx * a_len..(idx + 1) * a_len], m, m);
                    let lu = am.as_ref().partial_piv_lu();
                    if near_singular_lu(&lu) {
                        return Err(Error::Singular);
                    }
                    let inv_m = lu.inverse();
                    push_mat_row_major(&mut res, inv_m.as_ref());
                }
                Ok(res)
            })
        }?;
        store_solver_vec(out, a.shape(), work_dt, false)
    }

    if solver_dt == DType::C128 {
        inv_impl::<c64>(a, solver_dt, batch_count, m, big, work_dt)
    } else {
        inv_impl::<f64>(a, solver_dt, batch_count, m, big, work_dt)
    }
}

/// `numpy.linalg.slogdet`: returns `(sign, logabsdet)` of a square matrix (or stack).
///
/// Singular matrices yield `(0, -inf)` and `0x0` matrices yield `(1, 0)` without raising [`Error::Singular`].
pub fn slogdet(a: &Array) -> Result<(Array, Array)> {
    let (work_dt, real_dt) = linalg_float_dtype(&[a])?;
    let nd = a.ndim();
    if nd < 2 || a.shape()[nd - 2] != a.shape()[nd - 1] {
        return Err(Error::ShapeMismatch);
    }
    let m = a.shape()[nd - 1];
    let batch = &a.shape()[..nd - 2];
    if batch.contains(&0) {
        return Ok((
            Array::zeros(work_dt, batch, Order::C)?,
            Array::zeros(real_dt, batch, Order::C)?,
        ));
    }
    let batch_count: usize = batch.iter().product();
    if m == 0 {
        let ones = vec![1.0f64; batch_count];
        let zeros = vec![0.0f64; batch_count];
        let sign = if work_dt.is_complex() {
            let v: Vec<c64> = ones.into_iter().map(c64::from_real).collect();
            store_solver_vec(v, batch, work_dt, false)?
        } else {
            store_real_vec(ones, batch, real_dt, false)?
        };
        let logd = store_real_vec(zeros, batch, real_dt, true)?;
        return Ok((sign, logd));
    }

    let solver_dt = solver_work_dtype(work_dt);
    let big = a.len() >= 1 << 20;

    #[allow(clippy::too_many_arguments)]
    fn slogdet_impl<T: SolverScalar>(
        a: &Array,
        solver_dt: DType,
        batch_count: usize,
        m: usize,
        big: bool,
        batch: &[usize],
        work_dt: DType,
        real_dt: DType,
    ) -> Result<(Array, Array)> {
        let va = load_solver_vec::<T>(a, solver_dt)?;
        let a_len = m * m;
        let (signs, logs) = unsafe {
            par::faer(big, || -> (Vec<T>, Vec<f64>) {
                let mut signs = Vec::with_capacity(batch_count);
                let mut logs = Vec::with_capacity(batch_count);
                for idx in 0..batch_count {
                    let am = mat_from_row_major(&va[idx * a_len..(idx + 1) * a_len], m, m);
                    let lu = am.as_ref().partial_piv_lu();
                    let (forward, _) = lu.P().arrays();
                    let mut seen = vec![false; forward.len()];
                    let mut p_sign = 1.0f64;
                    for start in 0..forward.len() {
                        let mut i = start;
                        while !seen[i] {
                            seen[i] = true;
                            i = forward[i];
                            if i != start && !seen[i] {
                                p_sign = -p_sign;
                            }
                        }
                    }
                    let mut sign = T::from_real(p_sign);
                    let mut log = 0.0f64;
                    let mut zero_pivot = false;
                    for i in 0..m {
                        let x = lu.U()[(i, i)];
                        let mag = x.abs_val();
                        if mag == 0.0 {
                            zero_pivot = true;
                            break;
                        }
                        sign *= x.unit_phase();
                        log += mag.ln();
                    }
                    if zero_pivot || near_singular_lu(&lu) && log == f64::NEG_INFINITY {
                        signs.push(T::from_real(0.0));
                        logs.push(f64::NEG_INFINITY);
                    } else {
                        signs.push(sign);
                        logs.push(log);
                    }
                }
                (signs, logs)
            })
        };
        Ok((
            store_solver_vec(signs, batch, work_dt, false)?,
            store_real_vec(logs, batch, real_dt, true)?,
        ))
    }

    if solver_dt == DType::C128 {
        slogdet_impl::<c64>(a, solver_dt, batch_count, m, big, batch, work_dt, real_dt)
    } else {
        slogdet_impl::<f64>(a, solver_dt, batch_count, m, big, batch, work_dt, real_dt)
    }
}

/// `numpy.linalg.det`: determinant of a square matrix (or stack).
pub fn det(a: &Array) -> Result<Array> {
    let (sign, logd) = slogdet(a)?;
    if sign.is_empty() {
        return Ok(sign);
    }
    let work_dt = sign.dtype();
    let shape = sign.shape().to_vec();
    let log64 = cast_array(&logd, DType::F64)?;
    let logs = log64.as_slice::<f64>().expect("C-contiguous");
    if work_dt.is_complex() {
        let sc = cast_array(&sign, DType::C128)?;
        let ss = sc.as_slice::<Complex<f64>>().expect("C-contiguous");
        let vals: Vec<c64> = ss
            .iter()
            .zip(logs)
            .map(|(&s, &l)| {
                if (s.re == 0.0 && s.im == 0.0) || l == f64::NEG_INFINITY {
                    c64::new(0.0, 0.0)
                } else {
                    let mag = l.exp();
                    c64::new(s.re * mag, s.im * mag)
                }
            })
            .collect();
        store_solver_vec(vals, &shape, work_dt, true)
    } else {
        let sf = cast_array(&sign, DType::F64)?;
        let ss = sf.as_slice::<f64>().expect("C-contiguous");
        let vals: Vec<f64> = ss
            .iter()
            .zip(logs)
            .map(|(&s, &l)| {
                if s == 0.0 || l == f64::NEG_INFINITY {
                    0.0
                } else {
                    s * l.exp()
                }
            })
            .collect();
        store_real_vec(vals, &shape, work_dt, true)
    }
}

/// `numpy.linalg.cholesky`: Cholesky factor (`L` if `!upper`, `U` if `upper`) of Hermitian/symmetric SPD matrix.
pub fn cholesky(a: &Array, upper: bool) -> Result<Array> {
    let (work_dt, _) = linalg_float_dtype(&[a])?;
    let nd = a.ndim();
    if nd < 2 || a.shape()[nd - 2] != a.shape()[nd - 1] {
        return Err(Error::ShapeMismatch);
    }
    let m = a.shape()[nd - 1];
    if a.is_empty() {
        return Array::zeros(work_dt, a.shape(), Order::C);
    }
    let batch_count: usize = a.shape()[..nd - 2].iter().product();
    let solver_dt = solver_work_dtype(work_dt);
    let big = a.len() >= 1 << 20;

    fn chol_impl<T: SolverScalar>(
        a: &Array,
        solver_dt: DType,
        batch_count: usize,
        m: usize,
        upper: bool,
        big: bool,
        work_dt: DType,
    ) -> Result<Array> {
        let va = load_solver_vec::<T>(a, solver_dt)?;
        let a_len = m * m;
        let side = if upper { Side::Upper } else { Side::Lower };
        let out = unsafe {
            par::faer(big, || -> Result<Vec<T>> {
                let mut res = Vec::with_capacity(batch_count * a_len);
                for idx in 0..batch_count {
                    let am = mat_from_row_major(&va[idx * a_len..(idx + 1) * a_len], m, m);
                    let chol = am
                        .as_ref()
                        .llt(side)
                        .map_err(|_| Error::NotPositiveDefinite)?;
                    let l = chol.L();
                    let (low, high) = (0..m)
                        .map(|i| l[(i, i)].real_part().powi(2))
                        .fold((f64::INFINITY, 0.0f64), |(lo, hi), x| {
                            (lo.min(x), hi.max(x))
                        });
                    if low <= m as f64 * f64::EPSILON * high {
                        return Err(Error::NotPositiveDefinite);
                    }
                    if upper {
                        push_adjoint_row_major(&mut res, l);
                    } else {
                        push_mat_row_major(&mut res, l);
                    }
                }
                Ok(res)
            })
        }?;
        store_solver_vec(out, a.shape(), work_dt, false)
    }

    if solver_dt == DType::C128 {
        chol_impl::<c64>(a, solver_dt, batch_count, m, upper, big, work_dt)
    } else {
        chol_impl::<f64>(a, solver_dt, batch_count, m, upper, big, work_dt)
    }
}

/// `numpy.linalg.qr`: QR decomposition `(q, r)` of a matrix (or stack).
pub fn qr(a: &Array, complete: bool) -> Result<(Array, Array)> {
    let (work_dt, _) = linalg_float_dtype(&[a])?;
    let nd = a.ndim();
    if nd < 2 {
        return Err(Error::ShapeMismatch);
    }
    let (m, n) = (a.shape()[nd - 2], a.shape()[nd - 1]);
    let batch = &a.shape()[..nd - 2];
    let k = if complete { m } else { m.min(n) };
    let mut q_shape = batch.to_vec();
    q_shape.extend([m, k]);
    let mut r_shape = batch.to_vec();
    r_shape.extend([k, n]);
    if a.is_empty() {
        return Ok((
            Array::zeros(work_dt, &q_shape, Order::C)?,
            Array::zeros(work_dt, &r_shape, Order::C)?,
        ));
    }
    let batch_count: usize = batch.iter().product();
    let solver_dt = solver_work_dtype(work_dt);
    let big = a.len() >= 1 << 20;

    #[allow(clippy::too_many_arguments)]
    fn qr_impl<T: SolverScalar>(
        a: &Array,
        solver_dt: DType,
        batch_count: usize,
        m: usize,
        n: usize,
        k: usize,
        complete: bool,
        big: bool,
        q_shape: &[usize],
        r_shape: &[usize],
        work_dt: DType,
    ) -> Result<(Array, Array)> {
        let va = load_solver_vec::<T>(a, solver_dt)?;
        let a_len = m * n;
        let (qs, rs) = unsafe {
            par::faer(big, || -> (Vec<T>, Vec<T>) {
                let mut qs = Vec::with_capacity(batch_count * m * k);
                let mut rs = Vec::with_capacity(batch_count * k * n);
                for idx in 0..batch_count {
                    let (am, e) = balanced_mat(mat_from_row_major(
                        &va[idx * a_len..(idx + 1) * a_len],
                        m,
                        n,
                    ));
                    let qr = am.as_ref().qr();
                    let q = if complete {
                        qr.compute_Q()
                    } else {
                        qr.compute_thin_Q()
                    };
                    let r_ref = if complete { qr.R() } else { qr.thin_R() };
                    push_mat_row_major(&mut qs, q.as_ref());
                    for i in 0..k {
                        for j in 0..n {
                            let val = if i < r_ref.nrows() {
                                r_ref[(i, j)].scale_pow2(e)
                            } else {
                                T::from_real(0.0)
                            };
                            rs.push(val);
                        }
                    }
                }
                (qs, rs)
            })
        };
        Ok((
            store_solver_vec(qs, q_shape, work_dt, false)?,
            store_solver_vec(rs, r_shape, work_dt, false)?,
        ))
    }

    if solver_dt == DType::C128 {
        qr_impl::<c64>(
            a,
            solver_dt,
            batch_count,
            m,
            n,
            k,
            complete,
            big,
            &q_shape,
            &r_shape,
            work_dt,
        )
    } else {
        qr_impl::<f64>(
            a,
            solver_dt,
            batch_count,
            m,
            n,
            k,
            complete,
            big,
            &q_shape,
            &r_shape,
            work_dt,
        )
    }
}

/// `numpy.linalg.svd`: singular value decomposition `(u, s, vh)` of a matrix (or stack).
pub fn svd(a: &Array, full_matrices: bool) -> Result<(Array, Array, Array)> {
    let (work_dt, real_dt) = linalg_float_dtype(&[a])?;
    let nd = a.ndim();
    if nd < 2 {
        return Err(Error::ShapeMismatch);
    }
    let (m, n) = (a.shape()[nd - 2], a.shape()[nd - 1]);
    let batch = &a.shape()[..nd - 2];
    let k = m.min(n);
    let u_cols = if full_matrices { m } else { k };
    let vh_rows = if full_matrices { n } else { k };
    let mut u_shape = batch.to_vec();
    u_shape.extend([m, u_cols]);
    let mut s_shape = batch.to_vec();
    s_shape.push(k);
    let mut vh_shape = batch.to_vec();
    vh_shape.extend([vh_rows, n]);

    if a.is_empty() {
        return Ok((
            Array::zeros(work_dt, &u_shape, Order::C)?,
            Array::zeros(real_dt, &s_shape, Order::C)?,
            Array::zeros(work_dt, &vh_shape, Order::C)?,
        ));
    }

    let batch_count: usize = batch.iter().product();
    let solver_dt = solver_work_dtype(work_dt);
    let big = a.len() >= 1 << 20;

    #[allow(clippy::too_many_arguments)]
    fn svd_impl<T: SolverScalar>(
        a: &Array,
        solver_dt: DType,
        batch_count: usize,
        m: usize,
        n: usize,
        k: usize,
        u_cols: usize,
        vh_rows: usize,
        full_matrices: bool,
        big: bool,
        u_shape: &[usize],
        s_shape: &[usize],
        vh_shape: &[usize],
        work_dt: DType,
        real_dt: DType,
    ) -> Result<(Array, Array, Array)> {
        let va = load_solver_vec::<T>(a, solver_dt)?;
        let a_len = m * n;
        let (us, ss, vhs) = unsafe {
            par::faer(big, || -> Result<(Vec<T>, Vec<f64>, Vec<T>)> {
                let mut us = Vec::with_capacity(batch_count * m * u_cols);
                let mut ss = Vec::with_capacity(batch_count * k);
                let mut vhs = Vec::with_capacity(batch_count * vh_rows * n);
                for idx in 0..batch_count {
                    let (am, e) = balanced_mat(mat_from_row_major(
                        &va[idx * a_len..(idx + 1) * a_len],
                        m,
                        n,
                    ));
                    let dec = if full_matrices {
                        am.as_ref().svd()
                    } else {
                        am.as_ref().thin_svd()
                    }
                    .map_err(|_| Error::NoConvergence)?;
                    push_mat_row_major(&mut us, dec.U());
                    for &sv in dec.S().column_vector().iter() {
                        ss.push(times_pow2_f64(sv.real_part(), e));
                    }
                    push_adjoint_row_major(&mut vhs, dec.V());
                }
                Ok((us, ss, vhs))
            })
        }?;
        Ok((
            store_solver_vec(us, u_shape, work_dt, false)?,
            store_real_vec(ss, s_shape, real_dt, false)?,
            store_solver_vec(vhs, vh_shape, work_dt, false)?,
        ))
    }

    if solver_dt == DType::C128 {
        svd_impl::<c64>(
            a,
            solver_dt,
            batch_count,
            m,
            n,
            k,
            u_cols,
            vh_rows,
            full_matrices,
            big,
            &u_shape,
            &s_shape,
            &vh_shape,
            work_dt,
            real_dt,
        )
    } else {
        svd_impl::<f64>(
            a,
            solver_dt,
            batch_count,
            m,
            n,
            k,
            u_cols,
            vh_rows,
            full_matrices,
            big,
            &u_shape,
            &s_shape,
            &vh_shape,
            work_dt,
            real_dt,
        )
    }
}

/// `numpy.linalg.svdvals`: singular values in descending order.
pub fn svdvals(a: &Array) -> Result<Array> {
    let (work_dt, real_dt) = linalg_float_dtype(&[a])?;
    let nd = a.ndim();
    if nd < 2 {
        return Err(Error::ShapeMismatch);
    }
    let (m, n) = (a.shape()[nd - 2], a.shape()[nd - 1]);
    let batch = &a.shape()[..nd - 2];
    let k = m.min(n);
    let mut s_shape = batch.to_vec();
    s_shape.push(k);
    if a.is_empty() {
        return Array::zeros(real_dt, &s_shape, Order::C);
    }

    let batch_count: usize = batch.iter().product();
    let solver_dt = solver_work_dtype(work_dt);
    let big = a.len() >= 1 << 20;

    #[allow(clippy::too_many_arguments)]
    fn svdvals_impl<T: SolverScalar>(
        a: &Array,
        solver_dt: DType,
        batch_count: usize,
        m: usize,
        n: usize,
        k: usize,
        big: bool,
        s_shape: &[usize],
        real_dt: DType,
    ) -> Result<Array> {
        let va = load_solver_vec::<T>(a, solver_dt)?;
        let a_len = m * n;
        let ss = unsafe {
            par::faer(big, || -> Result<Vec<f64>> {
                let mut ss = Vec::with_capacity(batch_count * k);
                for idx in 0..batch_count {
                    let (am, e) = balanced_mat(mat_from_row_major(
                        &va[idx * a_len..(idx + 1) * a_len],
                        m,
                        n,
                    ));
                    let s = T::singular_values_from_mat(&am)?;
                    for sv in s {
                        ss.push(times_pow2_f64(sv, e));
                    }
                }
                Ok(ss)
            })
        }?;
        store_real_vec(ss, s_shape, real_dt, false)
    }

    if solver_dt == DType::C128 {
        svdvals_impl::<c64>(a, solver_dt, batch_count, m, n, k, big, &s_shape, real_dt)
    } else {
        svdvals_impl::<f64>(a, solver_dt, batch_count, m, n, k, big, &s_shape, real_dt)
    }
}

/// `numpy.linalg.eigh`: eigenvalues (ascending) and eigenvectors of a symmetric/Hermitian matrix (or stack).
pub fn eigh(a: &Array, upper: bool) -> Result<(Array, Array)> {
    let (work_dt, real_dt) = linalg_float_dtype(&[a])?;
    let nd = a.ndim();
    if nd < 2 || a.shape()[nd - 2] != a.shape()[nd - 1] {
        return Err(Error::ShapeMismatch);
    }
    let m = a.shape()[nd - 1];
    let batch = &a.shape()[..nd - 2];
    let mut w_shape = batch.to_vec();
    w_shape.push(m);
    if a.is_empty() {
        return Ok((
            Array::zeros(real_dt, &w_shape, Order::C)?,
            Array::zeros(work_dt, a.shape(), Order::C)?,
        ));
    }

    let batch_count: usize = batch.iter().product();
    let solver_dt = solver_work_dtype(work_dt);
    let big = a.len() >= 1 << 20;

    #[allow(clippy::too_many_arguments)]
    fn eigh_impl<T: SolverScalar>(
        a: &Array,
        solver_dt: DType,
        batch_count: usize,
        m: usize,
        upper: bool,
        big: bool,
        w_shape: &[usize],
        work_dt: DType,
        real_dt: DType,
    ) -> Result<(Array, Array)> {
        let va = load_solver_vec::<T>(a, solver_dt)?;
        let a_len = m * m;
        let side = if upper { Side::Upper } else { Side::Lower };
        let (ws, vs) = unsafe {
            par::faer(big, || -> Result<(Vec<f64>, Vec<T>)> {
                let mut ws = Vec::with_capacity(batch_count * m);
                let mut vs = Vec::with_capacity(batch_count * a_len);
                for idx in 0..batch_count {
                    let (am, e) = balanced_mat(mat_from_row_major(
                        &va[idx * a_len..(idx + 1) * a_len],
                        m,
                        m,
                    ));
                    let dec = am
                        .as_ref()
                        .self_adjoint_eigen(side)
                        .map_err(|_| Error::NoConvergence)?;
                    for &w in dec.S().column_vector().iter() {
                        ws.push(times_pow2_f64(w.real_part(), e));
                    }
                    push_mat_row_major(&mut vs, dec.U());
                }
                Ok((ws, vs))
            })
        }?;
        Ok((
            store_real_vec(ws, w_shape, real_dt, false)?,
            store_solver_vec(vs, a.shape(), work_dt, false)?,
        ))
    }

    if solver_dt == DType::C128 {
        eigh_impl::<c64>(
            a,
            solver_dt,
            batch_count,
            m,
            upper,
            big,
            &w_shape,
            work_dt,
            real_dt,
        )
    } else {
        eigh_impl::<f64>(
            a,
            solver_dt,
            batch_count,
            m,
            upper,
            big,
            &w_shape,
            work_dt,
            real_dt,
        )
    }
}

/// `numpy.linalg.eigvalsh`: eigenvalues (ascending) of a symmetric/Hermitian matrix (or stack).
pub fn eigvalsh(a: &Array, upper: bool) -> Result<Array> {
    let (work_dt, real_dt) = linalg_float_dtype(&[a])?;
    let nd = a.ndim();
    if nd < 2 || a.shape()[nd - 2] != a.shape()[nd - 1] {
        return Err(Error::ShapeMismatch);
    }
    let m = a.shape()[nd - 1];
    let batch = &a.shape()[..nd - 2];
    let mut w_shape = batch.to_vec();
    w_shape.push(m);
    if a.is_empty() {
        return Array::zeros(real_dt, &w_shape, Order::C);
    }

    let batch_count: usize = batch.iter().product();
    let solver_dt = solver_work_dtype(work_dt);
    let big = a.len() >= 1 << 20;

    #[allow(clippy::too_many_arguments)]
    fn eigvalsh_impl<T: SolverScalar>(
        a: &Array,
        solver_dt: DType,
        batch_count: usize,
        m: usize,
        upper: bool,
        big: bool,
        w_shape: &[usize],
        real_dt: DType,
    ) -> Result<Array> {
        let va = load_solver_vec::<T>(a, solver_dt)?;
        let a_len = m * m;
        let ws = unsafe {
            par::faer(big, || -> Result<Vec<f64>> {
                let mut ws = Vec::with_capacity(batch_count * m);
                for idx in 0..batch_count {
                    let am = mat_from_row_major(&va[idx * a_len..(idx + 1) * a_len], m, m);
                    // Work around faer 0.24.4 `self_adjoint_eigenvalues(Side::Upper)` using `.transpose()` instead of `.adjoint()`.
                    let am = if upper { am.adjoint().to_owned() } else { am };
                    let (am, e) = balanced_mat(am);
                    let w = T::self_adjoint_eigenvalues_lower(&am)?;
                    for wi in w {
                        ws.push(times_pow2_f64(wi, e));
                    }
                }
                Ok(ws)
            })
        }?;
        store_real_vec(ws, w_shape, real_dt, false)
    }

    if solver_dt == DType::C128 {
        eigvalsh_impl::<c64>(a, solver_dt, batch_count, m, upper, big, &w_shape, real_dt)
    } else {
        eigvalsh_impl::<f64>(a, solver_dt, batch_count, m, upper, big, &w_shape, real_dt)
    }
}

/// `numpy.linalg.eig`: eigenvalues and right eigenvectors of a square matrix (or stack).
///
/// For real inputs whose eigenvalues are all real, returns real dtype (`F32`/`F64`); otherwise
/// returns complex dtype (`C64`/`C128`), matching NumPy 2.x.
pub fn eig(a: &Array) -> Result<Eig> {
    let (work_dt, real_dt) = linalg_float_dtype(&[a])?;
    let nd = a.ndim();
    if nd < 2 || a.shape()[nd - 2] != a.shape()[nd - 1] {
        return Err(Error::ShapeMismatch);
    }
    let m = a.shape()[nd - 1];
    let batch = &a.shape()[..nd - 2];
    let mut val_shape = batch.to_vec();
    val_shape.push(m);
    if a.is_empty() {
        return Ok(Eig {
            eigenvalues: Array::zeros(work_dt, &val_shape, Order::C)?,
            eigenvectors: Array::zeros(work_dt, a.shape(), Order::C)?,
        });
    }

    let batch_count: usize = batch.iter().product();
    let solver_dt = solver_work_dtype(work_dt);
    let big = a.len() >= 1 << 20;

    #[allow(clippy::too_many_arguments)]
    fn eig_impl<T: SolverScalar>(
        a: &Array,
        solver_dt: DType,
        batch_count: usize,
        m: usize,
        big: bool,
        val_shape: &[usize],
        work_dt: DType,
        real_dt: DType,
    ) -> Result<Eig> {
        let va = load_solver_vec::<T>(a, solver_dt)?;
        let a_len = m * m;
        let (vals, vecs, any_complex_eig) = unsafe {
            par::faer(big, || -> Result<(Vec<c64>, Vec<c64>, bool)> {
                let mut vals = Vec::with_capacity(batch_count * m);
                let mut vecs = Vec::with_capacity(batch_count * a_len);
                let mut has_imag = false;
                for idx in 0..batch_count {
                    let (am, e) = balanced_mat(mat_from_row_major(
                        &va[idx * a_len..(idx + 1) * a_len],
                        m,
                        m,
                    ));
                    let (w, u) = T::eigen_from_mat(&am)?;
                    for wi in w {
                        let scaled = wi.scale_pow2(e);
                        if scaled.im != 0.0 {
                            has_imag = true;
                        }
                        vals.push(scaled);
                    }
                    let mut col_norms = vec![1.0f64; m];
                    for (j, cn) in col_norms.iter_mut().enumerate() {
                        let mut n2 = 0.0f64;
                        for i in 0..m {
                            let c = u[(i, j)];
                            n2 += c.re * c.re + c.im * c.im;
                        }
                        let nrm = n2.sqrt();
                        if nrm > 0.0 {
                            *cn = nrm;
                        }
                    }
                    for i in 0..m {
                        for (j, &cn) in col_norms.iter().enumerate() {
                            let c = u[(i, j)];
                            vecs.push(c64::new(c.re / cn, c.im / cn));
                        }
                    }
                }
                Ok((vals, vecs, has_imag))
            })
        }?;
        if !work_dt.is_complex() && !any_complex_eig {
            let rvals: Vec<f64> = vals.into_iter().map(|z| z.re).collect();
            let rvecs: Vec<f64> = vecs.into_iter().map(|z| z.re).collect();
            Ok(Eig {
                eigenvalues: store_real_vec(rvals, val_shape, real_dt, false)?,
                eigenvectors: store_real_vec(rvecs, a.shape(), real_dt, false)?,
            })
        } else {
            let c_dt = if real_dt == DType::F32 {
                DType::C64
            } else {
                DType::C128
            };
            Ok(Eig {
                eigenvalues: store_solver_vec(vals, val_shape, c_dt, false)?,
                eigenvectors: store_solver_vec(vecs, a.shape(), c_dt, false)?,
            })
        }
    }

    if solver_dt == DType::C128 {
        eig_impl::<c64>(
            a,
            solver_dt,
            batch_count,
            m,
            big,
            &val_shape,
            work_dt,
            real_dt,
        )
    } else {
        eig_impl::<f64>(
            a,
            solver_dt,
            batch_count,
            m,
            big,
            &val_shape,
            work_dt,
            real_dt,
        )
    }
}

/// `numpy.linalg.eigvals`: eigenvalues of a square matrix (or stack).
pub fn eigvals(a: &Array) -> Result<EigVals> {
    let (work_dt, real_dt) = linalg_float_dtype(&[a])?;
    let nd = a.ndim();
    if nd < 2 || a.shape()[nd - 2] != a.shape()[nd - 1] {
        return Err(Error::ShapeMismatch);
    }
    let m = a.shape()[nd - 1];
    let batch = &a.shape()[..nd - 2];
    let mut val_shape = batch.to_vec();
    val_shape.push(m);
    if a.is_empty() {
        return Array::zeros(work_dt, &val_shape, Order::C);
    }

    let batch_count: usize = batch.iter().product();
    let solver_dt = solver_work_dtype(work_dt);
    let big = a.len() >= 1 << 20;

    #[allow(clippy::too_many_arguments)]
    fn eigvals_impl<T: SolverScalar>(
        a: &Array,
        solver_dt: DType,
        batch_count: usize,
        m: usize,
        big: bool,
        val_shape: &[usize],
        work_dt: DType,
        real_dt: DType,
    ) -> Result<EigVals> {
        let va = load_solver_vec::<T>(a, solver_dt)?;
        let a_len = m * m;
        let (vals, any_complex_eig) = unsafe {
            par::faer(big, || -> Result<(Vec<c64>, bool)> {
                let mut vals = Vec::with_capacity(batch_count * m);
                let mut has_imag = false;
                for idx in 0..batch_count {
                    let (am, e) = balanced_mat(mat_from_row_major(
                        &va[idx * a_len..(idx + 1) * a_len],
                        m,
                        m,
                    ));
                    let w = T::eigenvalues_from_mat(&am)?;
                    for wi in w {
                        let scaled = wi.scale_pow2(e);
                        if scaled.im != 0.0 {
                            has_imag = true;
                        }
                        vals.push(scaled);
                    }
                }
                Ok((vals, has_imag))
            })
        }?;
        if !work_dt.is_complex() && !any_complex_eig {
            let rvals: Vec<f64> = vals.into_iter().map(|z| z.re).collect();
            store_real_vec(rvals, val_shape, real_dt, false)
        } else {
            let c_dt = if real_dt == DType::F32 {
                DType::C64
            } else {
                DType::C128
            };
            store_solver_vec(vals, val_shape, c_dt, false)
        }
    }

    if solver_dt == DType::C128 {
        eigvals_impl::<c64>(
            a,
            solver_dt,
            batch_count,
            m,
            big,
            &val_shape,
            work_dt,
            real_dt,
        )
    } else {
        eigvals_impl::<f64>(
            a,
            solver_dt,
            batch_count,
            m,
            big,
            &val_shape,
            work_dt,
            real_dt,
        )
    }
}

/// `numpy.linalg.lstsq`: least-squares solution `(x, residuals, rank, s)` to `a @ x = b`.
pub fn lstsq(a: &Array, b: &Array, rcond: Option<f64>) -> Result<Lstsq> {
    let (work_dt, real_dt) = linalg_float_dtype(&[a, b])?;
    if a.ndim() != 2 || !(1..=2).contains(&b.ndim()) {
        return Err(Error::ShapeMismatch);
    }
    let (m, n) = (a.shape()[0], a.shape()[1]);
    let b_is_1d = b.ndim() == 1;
    let nrhs = if b_is_1d { 1 } else { b.shape()[1] };
    if b.shape()[0] != m {
        return Err(Error::ShapeMismatch);
    }
    let rcond_val = rcond.unwrap_or(f64::EPSILON * m.max(n) as f64);
    if !rcond_val.is_finite() || rcond_val < 0.0 {
        return Err(Error::InvalidValue);
    }

    let x_shape: &[usize] = if b_is_1d { &[n] } else { &[n, nrhs] };
    let k = m.min(n);
    if a.is_empty() || b.is_empty() {
        return Ok(Lstsq {
            x: Array::zeros(work_dt, x_shape, Order::C)?,
            residuals: Array::zeros(real_dt, &[0], Order::C)?,
            rank: 0,
            s: Array::zeros(real_dt, &[k], Order::C)?,
        });
    }

    let solver_dt = solver_work_dtype(work_dt);
    let big = m * n >= 1 << 20;

    type LstsqRaw<T> = (Vec<T>, Vec<f64>, usize, Vec<f64>);

    #[allow(clippy::too_many_arguments)]
    fn lstsq_impl<T: SolverScalar>(
        a: &Array,
        b: &Array,
        solver_dt: DType,
        m: usize,
        n: usize,
        nrhs: usize,
        rcond_val: f64,
        big: bool,
        x_shape: &[usize],
        work_dt: DType,
        real_dt: DType,
    ) -> Result<Lstsq> {
        let va = load_solver_vec::<T>(a, solver_dt)?;
        let vb = load_solver_vec::<T>(b, solver_dt)?;
        let (x_vec, res_vec, rank, s_vec) = unsafe {
            par::faer(big, || -> Result<LstsqRaw<T>> {
                let am = mat_from_row_major(&va, m, n);
                let bm = mat_from_row_major(&vb, m, nrhs);
                let (bal, e) = balanced_mat(am.clone());
                let dec = bal.as_ref().thin_svd().map_err(|_| Error::NoConvergence)?;
                let sv: Vec<f64> = dec
                    .S()
                    .column_vector()
                    .iter()
                    .map(|s| times_pow2_f64(s.real_part(), e))
                    .collect();
                let cutoff = rcond_val * sv.first().copied().unwrap_or(0.0);
                let rank = sv.iter().filter(|&&s| s > cutoff).count();
                let mut c = dec.U().adjoint() * &bm;
                for (i, &s) in sv.iter().enumerate() {
                    let scale = if s > cutoff { 1.0 / s } else { 0.0 };
                    for j in 0..nrhs {
                        c[(i, j)] *= T::from_real(scale);
                    }
                }
                let xm = dec.V() * &c;
                let residuals = if rank == n && m > n {
                    let r = &bm - &am * &xm;
                    (0..nrhs)
                        .map(|j| {
                            (0..m)
                                .map(|i| {
                                    let mag = r[(i, j)].abs_val();
                                    mag * mag
                                })
                                .sum()
                        })
                        .collect()
                } else {
                    Vec::new()
                };
                let mut xv = Vec::with_capacity(n * nrhs);
                push_mat_row_major(&mut xv, xm.as_ref());
                Ok((xv, residuals, rank, sv))
            })
        }?;
        let res_len = res_vec.len();
        let s_len = s_vec.len();
        Ok(Lstsq {
            x: store_solver_vec(x_vec, x_shape, work_dt, false)?,
            residuals: store_real_vec(res_vec, &[res_len], real_dt, false)?,
            rank,
            s: store_real_vec(s_vec, &[s_len], real_dt, false)?,
        })
    }

    if solver_dt == DType::C128 {
        lstsq_impl::<c64>(
            a, b, solver_dt, m, n, nrhs, rcond_val, big, x_shape, work_dt, real_dt,
        )
    } else {
        lstsq_impl::<f64>(
            a, b, solver_dt, m, n, nrhs, rcond_val, big, x_shape, work_dt, real_dt,
        )
    }
}

/// `numpy.linalg.pinv`: Moore-Penrose pseudo-inverse of a matrix (or stack).
pub fn pinv(a: &Array, rcond: Option<f64>, hermitian: bool) -> Result<Array> {
    let (work_dt, real_dt) = linalg_float_dtype(&[a])?;
    let nd = a.ndim();
    if nd < 2 {
        return Err(Error::ShapeMismatch);
    }
    let (m, n) = (a.shape()[nd - 2], a.shape()[nd - 1]);
    if hermitian && m != n {
        return Err(Error::ShapeMismatch);
    }
    let eps = if real_dt == DType::F32 {
        f32::EPSILON as f64
    } else {
        f64::EPSILON
    };
    let rcond_val = rcond.unwrap_or_else(|| (m.max(n) as f64) * eps);
    if !rcond_val.is_finite() || rcond_val < 0.0 {
        return Err(Error::InvalidValue);
    }

    let batch = &a.shape()[..nd - 2];
    let mut out_shape = batch.to_vec();
    out_shape.extend([n, m]);
    if a.is_empty() {
        return Array::zeros(work_dt, &out_shape, Order::C);
    }
    let batch_count: usize = batch.iter().product();
    let solver_dt = solver_work_dtype(work_dt);
    let big = a.len() >= 1 << 20;

    #[allow(clippy::too_many_arguments)]
    fn pinv_impl<T: SolverScalar>(
        a: &Array,
        solver_dt: DType,
        batch_count: usize,
        m: usize,
        n: usize,
        rcond_val: f64,
        hermitian: bool,
        big: bool,
        out_shape: &[usize],
        work_dt: DType,
    ) -> Result<Array> {
        let va = load_solver_vec::<T>(a, solver_dt)?;
        let a_len = m * n;
        let out = unsafe {
            par::faer(big, || -> Result<Vec<T>> {
                let mut res = Vec::with_capacity(batch_count * n * m);
                for idx in 0..batch_count {
                    let (am, e) = balanced_mat(mat_from_row_major(
                        &va[idx * a_len..(idx + 1) * a_len],
                        m,
                        n,
                    ));
                    if hermitian {
                        let eig = am
                            .as_ref()
                            .self_adjoint_eigen(Side::Lower)
                            .map_err(|_| Error::NoConvergence)?;
                        let w: Vec<f64> = eig
                            .S()
                            .column_vector()
                            .iter()
                            .map(|x| times_pow2_f64(x.real_part(), e))
                            .collect();
                        let max_w = w.iter().map(|x| x.abs()).fold(0.0, f64::max);
                        let cutoff = rcond_val * max_w;
                        let mut v_scaled = eig.U().to_owned();
                        for (j, &wj) in w.iter().enumerate() {
                            let scale = if wj.abs() > cutoff { 1.0 / wj } else { 0.0 };
                            for i in 0..m {
                                v_scaled[(i, j)] *= T::from_real(scale);
                            }
                        }
                        let pm = &v_scaled * eig.U().adjoint();
                        push_mat_row_major(&mut res, pm.as_ref());
                    } else {
                        let svd = am.as_ref().thin_svd().map_err(|_| Error::NoConvergence)?;
                        let s: Vec<f64> = svd
                            .S()
                            .column_vector()
                            .iter()
                            .map(|x| times_pow2_f64(x.real_part(), e))
                            .collect();
                        let cutoff = rcond_val * s.iter().copied().fold(0.0, f64::max);
                        let mut v = svd.V().to_owned();
                        for (j, &sj) in s.iter().enumerate() {
                            let scale = if sj > cutoff { 1.0 / sj } else { 0.0 };
                            for i in 0..n {
                                v[(i, j)] *= T::from_real(scale);
                            }
                        }
                        let pm = &v * svd.U().adjoint();
                        push_mat_row_major(&mut res, pm.as_ref());
                    }
                }
                Ok(res)
            })
        }?;
        store_solver_vec(out, out_shape, work_dt, false)
    }

    if solver_dt == DType::C128 {
        pinv_impl::<c64>(
            a,
            solver_dt,
            batch_count,
            m,
            n,
            rcond_val,
            hermitian,
            big,
            &out_shape,
            work_dt,
        )
    } else {
        pinv_impl::<f64>(
            a,
            solver_dt,
            batch_count,
            m,
            n,
            rcond_val,
            hermitian,
            big,
            &out_shape,
            work_dt,
        )
    }
}

/// `numpy.linalg.tensorsolve`: solves tensor equation `a x = b` for `x`.
pub fn tensorsolve(a: &Array, b: &Array, axes: Option<&[isize]>) -> Result<Array> {
    let _ = linalg_float_dtype(&[a, b])?;
    if a.ndim() == 0 {
        return Err(Error::ShapeMismatch);
    }
    let a_moved = match axes {
        Some(ax) => {
            let resolved = normalize_axes(ax, a.ndim())?;
            let mut perm: Vec<usize> = (0..a.ndim()).filter(|i| !resolved.contains(i)).collect();
            perm.extend_from_slice(&resolved);
            a.permute(&perm)?
        }
        None => a.clone(),
    };
    let nb = b.ndim();
    if a_moved.ndim() < nb || &a_moved.shape()[..nb] != b.shape() {
        return Err(Error::ShapeMismatch);
    }
    let out_shape = &a_moved.shape()[nb..];
    let prod: usize = b.shape().iter().product();
    let rhs_prod: usize = out_shape.iter().product();
    if prod != rhs_prod {
        return Err(Error::ShapeMismatch);
    }
    if prod == 0 {
        return Err(Error::Empty);
    }
    let a2 = reshape_c(&a_moved, &[prod, prod])?;
    let b1 = reshape_c(b, &[prod])?;
    let x1 = solve(&a2, &b1)?;
    reshape_c(&x1, out_shape)
}

/// `numpy.linalg.tensorinv`: computes the tensor inverse across the first `ind` axes (`ind > 0`).
pub fn tensorinv(a: &Array, ind: usize) -> Result<Array> {
    let _ = linalg_float_dtype(&[a])?;
    if ind == 0 || ind > a.ndim() {
        return Err(Error::ShapeMismatch);
    }
    if a.is_empty() {
        return Err(Error::Empty);
    }
    let old = a.shape();
    let prod: usize = old[..ind].iter().product();
    let rest: usize = old[ind..].iter().product();
    if prod != rest {
        return Err(Error::ShapeMismatch);
    }
    let mut out_shape = Vec::with_capacity(old.len());
    out_shape.extend_from_slice(&old[ind..]);
    out_shape.extend_from_slice(&old[..ind]);
    let a2 = reshape_c(a, &[prod, prod])?;
    let inv2 = inv(&a2)?;
    reshape_c(&inv2, &out_shape)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::complex::conj;

    fn c128(v: &[(f64, f64)], shape: &[usize]) -> Array {
        Array::from_vec(
            v.iter().map(|&(re, im)| Complex::new(re, im)).collect(),
            shape,
        )
        .unwrap()
    }

    fn c64(v: &[(f32, f32)], shape: &[usize]) -> Array {
        Array::from_vec(
            v.iter().map(|&(re, im)| Complex::new(re, im)).collect(),
            shape,
        )
        .unwrap()
    }

    fn approx_c128(a: &[Complex<f64>], b: &[Complex<f64>], tol: f64) -> bool {
        a.len() == b.len()
            && a.iter()
                .zip(b)
                .all(|(x, y)| (x.re - y.re).abs() < tol && (x.im - y.im).abs() < tol)
    }

    #[test]
    fn products_real_and_complex_and_10d() {
        // Real & mixed matmul + 10D batch broadcast
        let a = Array::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
        let b = Array::from_vec(vec![5.0f32, 6.0], &[2]).unwrap();
        let mv = matmul(&a, &b).unwrap();
        assert_eq!(mv.dtype(), DType::F32);
        assert_eq!(mv.to_vec::<f32>().unwrap(), [17.0, 39.0]);

        let a10 = Array::ones(DType::F64, &[2, 1, 1, 1, 1, 1, 1, 1, 2, 3], Order::F).unwrap();
        let b10 = Array::ones(DType::F64, &[1, 2, 1, 1, 1, 1, 1, 1, 3, 2], Order::C).unwrap();
        let m10 = matmul(&a10, &b10).unwrap();
        assert_eq!(m10.shape(), &[2, 2, 1, 1, 1, 1, 1, 1, 2, 2]);
        assert!(m10.to_vec::<f64>().unwrap().iter().all(|&x| x == 3.0));

        // Complex matmul, dot, vdot (conjugates first arg!), inner, outer, vecdot, cross
        let z1 = c128(&[(1.0, 2.0), (3.0, 4.0)], &[2]);
        let z2 = c128(&[(5.0, 6.0), (7.0, 8.0)], &[2]);
        // dot does NOT conjugate: (1+2i)(5+6i) + (3+4i)(7+8i) = -7+16i + -11+52i = -18+68i
        assert_eq!(
            dot(&z1, &z2).unwrap().to_vec::<Complex<f64>>().unwrap(),
            [Complex::new(-18.0, 68.0)]
        );
        // vdot conjugates z1: (1-2i)(5+6i) + (3-4i)(7+8i) = 17-4i + 53-4i = 70-8i
        assert_eq!(
            vdot(&z1, &z2).unwrap().to_vec::<Complex<f64>>().unwrap(),
            [Complex::new(70.0, -8.0)]
        );
        let vd = vecdot(&z1, &z2, -1).unwrap();
        assert_eq!(
            vd.to_vec::<Complex<f64>>().unwrap(),
            [Complex::new(70.0, -8.0)]
        );

        let zm1 = c128(&[(1.0, 1.0), (2.0, -1.0), (0.0, 1.0), (3.0, 0.0)], &[2, 2]);
        let zm2 = c128(&[(2.0, 0.0), (1.0, 1.0), (1.0, -1.0), (0.0, 2.0)], &[2, 2]);
        let zm = matmul(&zm1, &zm2).unwrap();
        assert_eq!(zm.dtype(), DType::C128);
        assert_eq!(
            zm.to_vec::<Complex<f64>>().unwrap(),
            [
                Complex::new(3.0, -1.0),
                Complex::new(2.0, 6.0),
                Complex::new(3.0, -1.0),
                Complex::new(-1.0, 7.0),
            ]
        );

        let k = kron(
            &Array::from_vec(vec![1i64, 2], &[2]).unwrap(),
            &c128(&[(0.0, 1.0), (2.0, 0.0)], &[2]),
        )
        .unwrap();
        assert_eq!(
            k.to_vec::<Complex<f64>>().unwrap(),
            [
                Complex::new(0.0, 1.0),
                Complex::new(2.0, 0.0),
                Complex::new(0.0, 2.0),
                Complex::new(4.0, 0.0),
            ]
        );

        let ca = c64(&[(1.0, 0.0), (0.0, 1.0), (0.0, 0.0)], &[3]);
        let cb = c64(&[(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)], &[3]);
        let cc = cross(&ca, &cb, -1).unwrap();
        assert_eq!(cc.dtype(), DType::C64);
        assert_eq!(
            cc.to_vec::<Complex<f32>>().unwrap(),
            [
                Complex::new(-1.0, 0.0),
                Complex::new(0.0, -1.0),
                Complex::new(1.0, 0.0)
            ]
        );

        let mv_c = matvec(&zm1, &z1).unwrap();
        assert_eq!(mv_c.shape(), &[2]);
        let vm_c = vecmat(&z1, &zm1).unwrap();
        assert_eq!(vm_c.shape(), &[2]);
        let md = multi_dot(&[&zm1, &zm2, &zm1]).unwrap();
        assert_eq!(md.shape(), &[2, 2]);
        assert_eq!(outer(&z1, &z2).unwrap().shape(), &[2, 2]);
        assert_eq!(inner(&zm1, &zm2).unwrap().shape(), &[2, 2]);
    }

    #[test]
    fn einsum_and_einsum_path_real_and_complex() {
        let f = Array::zeros(DType::F64, &[2, 3, 5], Order::F).unwrap();
        let g = Array::zeros(DType::F64, &[4, 3], Order::F).unwrap();
        let ep = einsum_path(
            "...ft,mf->...mt",
            &[f.shape(), g.shape()],
            EinsumOptimize::Greedy,
        )
        .unwrap();
        assert!(!ep.steps.is_empty());
        assert!(ep.report.contains("Complete contraction"));
        assert!(ep.report.contains("Optimized FLOP count"));

        let res_k = einsum(
            "...ft,mf->...mt",
            &[&f, &g],
            EinsumOptimize::Greedy,
            CopyOrder::K,
            None,
            Casting::Safe,
        )
        .unwrap();
        assert_eq!(res_k.shape(), &[2, 4, 5]);
        assert_eq!(res_k.strides(), &[32, 8, 64]);

        // Trace via einsum on complex matrix + casting error check
        let cm = c128(&[(1.0, 2.0), (0.0, 0.0), (0.0, 0.0), (3.0, -1.0)], &[2, 2]);
        let tr = einsum(
            "ii->",
            &[&cm],
            EinsumOptimize::Optimal,
            CopyOrder::C,
            None,
            Casting::Safe,
        )
        .unwrap();
        assert_eq!(
            tr.to_vec::<Complex<f64>>().unwrap(),
            [Complex::new(4.0, 1.0)]
        );
        assert!(matches!(
            einsum(
                "ii->",
                &[&cm],
                EinsumOptimize::None,
                CopyOrder::C,
                Some(DType::F64),
                Casting::Safe
            ),
            Err(Error::CastError { .. })
        ));
    }

    #[test]
    fn norms_rank_power_diagonal_and_trace() {
        let z = c64(&[(3.0, 4.0), (0.0, 0.0), (0.0, 0.0), (0.0, 12.0)], &[2, 2]);
        let vn = vector_norm(&z, None, false, 2.0).unwrap();
        assert_eq!(vn.dtype(), DType::F32);
        assert!((vn.to_vec::<f32>().unwrap()[0] - 13.0).abs() < 1e-5);

        let mn = matrix_norm(&z, MatrixNormOrd::P1, true).unwrap();
        assert_eq!((mn.dtype(), mn.shape()), (DType::F32, &[1, 1][..]));
        assert!((mn.to_vec::<f32>().unwrap()[0] - 12.0).abs() < 1e-5);

        let un = norm(&z, Some(NormOrd::Nuc), Some(&[0, 1]), false).unwrap();
        assert!((un.to_vec::<f32>().unwrap()[0] - 17.0).abs() < 1e-4);

        let d = diagonal(&z, 0, -2, -1).unwrap();
        assert!(!d.is_writeable());
        assert!(d.shares_storage(&z));
        let tr = trace(&z, 0, -2, -1, None).unwrap();
        assert_eq!(
            tr.to_vec::<Complex<f32>>().unwrap(),
            [Complex::new(3.0, 16.0)]
        );

        let m = Array::from_vec(vec![1.0f64, 2.0, 2.0, 4.0], &[2, 2]).unwrap();
        let rk = matrix_rank(&m, None, false).unwrap();
        assert_eq!(rk.dtype(), INTP);
        assert_eq!(rk.to_vec::<i64>().unwrap(), [1]);

        let inv_m = Array::from_vec(vec![2.0f32, 0.0, 0.0, 4.0], &[2, 2]).unwrap();
        assert!((cond(&inv_m, None).unwrap().to_vec::<f32>().unwrap()[0] - 2.0).abs() < 1e-5);
        assert_eq!(
            matrix_power(&inv_m, -2).unwrap().to_vec::<f32>().unwrap(),
            [0.25, 0.0, 0.0, 0.0625]
        );
        assert_eq!(
            matrix_power(&inv_m, 0).unwrap().to_vec::<f32>().unwrap(),
            [1.0, 0.0, 0.0, 1.0]
        );
    }

    #[test]
    fn decompositions_and_solvers_real_complex_and_batched_10d() {
        // 1. Complex Hermitian Cholesky (both upper=false and upper=true)
        let herm = c128(&[(4.0, 0.0), (1.0, -2.0), (1.0, 2.0), (5.0, 0.0)], &[2, 2]);
        let l = cholesky(&herm, false).unwrap();
        let u = cholesky(&herm, true).unwrap();
        let l_lh = matmul(&l, &conj(&l.t(), None).unwrap()).unwrap();
        let uh_u = matmul(&conj(&u.t(), None).unwrap(), &u).unwrap();
        assert!(approx_c128(
            &l_lh.to_vec::<Complex<f64>>().unwrap(),
            &herm.to_vec::<Complex<f64>>().unwrap(),
            1e-12
        ));
        assert!(approx_c128(
            &uh_u.to_vec::<Complex<f64>>().unwrap(),
            &herm.to_vec::<Complex<f64>>().unwrap(),
            1e-12
        ));

        // 2. eigvalsh(upper=true) on complex Hermitian (verifies faer Side::Upper workaround!)
        let w_lo = eigvalsh(&herm, false).unwrap().to_vec::<f64>().unwrap();
        let w_hi = eigvalsh(&herm, true).unwrap().to_vec::<f64>().unwrap();
        assert!((w_lo[0] - w_hi[0]).abs() < 1e-12 && (w_lo[1] - w_hi[1]).abs() < 1e-12);
        let (ew, ev) = eigh(&herm, true).unwrap();
        assert_eq!(ew.dtype(), DType::F64);
        assert_eq!(ev.dtype(), DType::C128);

        // 3. Complex SVD (`U @ diag(S) @ Vh == A`)
        let rect = c128(
            &[
                (1.0, 1.0),
                (2.0, -1.0),
                (0.0, 3.0),
                (-1.0, 2.0),
                (4.0, 0.0),
                (1.0, 1.0),
            ],
            &[3, 2],
        );
        let (su, ss, svh) = svd(&rect, false).unwrap();
        assert_eq!(
            (su.dtype(), ss.dtype(), svh.dtype()),
            (DType::C128, DType::F64, DType::C128)
        );
        let sv = ss.to_vec::<f64>().unwrap();
        let diag_s = c128(
            &[(sv[0], 0.0), (0.0, 0.0), (0.0, 0.0), (sv[1], 0.0)],
            &[2, 2],
        );
        let recon = matmul(&matmul(&su, &diag_s).unwrap(), &svh).unwrap();
        assert!(approx_c128(
            &recon.to_vec::<Complex<f64>>().unwrap(),
            &rect.to_vec::<Complex<f64>>().unwrap(),
            1e-11
        ));

        // 4. eig / eigvals real-vs-complex output rule
        let sym = Array::from_vec(vec![2.0f32, 0.0, 0.0, 5.0], &[2, 2]).unwrap();
        let eig_real = eig(&sym).unwrap();
        assert_eq!(
            (eig_real.eigenvalues.dtype(), eig_real.eigenvectors.dtype()),
            (DType::F32, DType::F32)
        );
        assert_eq!(eigvals(&sym).unwrap().dtype(), DType::F32);

        let rot = Array::from_vec(vec![0.0f32, -1.0, 1.0, 0.0], &[2, 2]).unwrap();
        let eig_rot = eig(&rot).unwrap();
        assert_eq!(
            (eig_rot.eigenvalues.dtype(), eig_rot.eigenvectors.dtype()),
            (DType::C64, DType::C64)
        );
        assert_eq!(eigvals(&rot).unwrap().dtype(), DType::C64);

        // 5. det / slogdet singular, 0x0, and complex
        let sing = Array::zeros(DType::F64, &[2, 2], Order::C).unwrap();
        assert_eq!(det(&sing).unwrap().to_vec::<f64>().unwrap(), [0.0]);
        let (ssign, slog) = slogdet(&sing).unwrap();
        assert_eq!(ssign.to_vec::<f64>().unwrap(), [0.0]);
        assert_eq!(slog.to_vec::<f64>().unwrap(), [f64::NEG_INFINITY]);

        let e0 = Array::zeros(DType::F64, &[0, 0], Order::C).unwrap();
        assert_eq!(det(&e0).unwrap().to_vec::<f64>().unwrap(), [1.0]);
        let (es, el) = slogdet(&e0).unwrap();
        assert_eq!(
            (es.to_vec::<f64>().unwrap(), el.to_vec::<f64>().unwrap()),
            (vec![1.0], vec![0.0])
        );

        let cz = c128(&[(0.0, 1.0), (0.0, 0.0), (0.0, 0.0), (2.0, 0.0)], &[2, 2]);
        let (cs, cl) = slogdet(&cz).unwrap();
        assert_eq!(cs.dtype(), DType::C128);
        assert_eq!(cl.dtype(), DType::F64);
        assert!(approx_c128(
            &cs.to_vec::<Complex<f64>>().unwrap(),
            &[Complex::new(0.0, 1.0)],
            1e-12
        ));
        assert!((cl.to_vec::<f64>().unwrap()[0] - 2.0f64.ln()).abs() < 1e-12);

        // 6. 10D batched solve / inv / qr / pinv / det
        let mut eye10_data = Vec::new();
        for _ in 0..4 {
            eye10_data.extend_from_slice(&[2.0f64, 0.0, 0.0, 4.0]);
        }
        let a10 = Array::from_vec(eye10_data, &[2, 1, 1, 1, 1, 1, 1, 2, 2, 2]).unwrap();
        let b10 =
            Array::from_vec(vec![2.0f64, 8.0, 4.0, 16.0], &[1, 1, 1, 1, 1, 1, 1, 2, 2]).unwrap();
        let x10 = solve(&a10, &b10).unwrap();
        assert_eq!(x10.shape(), &[2, 1, 1, 1, 1, 1, 1, 2, 2, 2]);
        let b1 = Array::from_vec(vec![2.0f64, 8.0], &[2]).unwrap();
        assert_eq!(
            solve(&a10, &b1).unwrap().shape(),
            &[2, 1, 1, 1, 1, 1, 1, 2, 2]
        );
        assert_eq!(inv(&a10).unwrap().shape(), a10.shape());
        assert_eq!(det(&a10).unwrap().shape(), &[2, 1, 1, 1, 1, 1, 1, 2]);
        assert_eq!(qr(&a10, false).unwrap().0.shape(), a10.shape());
        assert_eq!(pinv(&a10, None, false).unwrap().shape(), a10.shape());

        // 7. lstsq, tensorsolve, tensorinv & error paths
        let la = c128(&[(1.0, 0.0), (0.0, 1.0), (1.0, 1.0)], &[3, 1]);
        let lb = c128(&[(2.0, 0.0), (0.0, 2.0), (2.0, 2.0)], &[3]);
        let fit = lstsq(&la, &lb, None).unwrap();
        assert_eq!(fit.rank, 1);
        assert!(approx_c128(
            &fit.x.to_vec::<Complex<f64>>().unwrap(),
            &[Complex::new(2.0, 0.0)],
            1e-12
        ));

        let eye4 = Array::from_vec(
            vec![
                1.0f64, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
            ],
            &[2, 2, 2, 2],
        )
        .unwrap();
        let ti = tensorinv(&eye4, 2).unwrap();
        assert_eq!(ti.shape(), &[2, 2, 2, 2]);
        let rhs = Array::from_vec(vec![1.0f64, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
        assert_eq!(
            tensorsolve(&eye4, &rhs, None)
                .unwrap()
                .to_vec::<f64>()
                .unwrap(),
            [1.0, 2.0, 3.0, 4.0]
        );

        assert_eq!(inv(&sing).unwrap_err(), Error::Singular);
        assert_eq!(
            cholesky(
                &Array::from_vec(vec![-1.0f64, 0.0, 0.0, 1.0], &[2, 2]).unwrap(),
                false
            )
            .unwrap_err(),
            Error::NotPositiveDefinite
        );
    }
}
