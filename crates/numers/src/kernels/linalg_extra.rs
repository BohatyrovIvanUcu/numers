//! Additional linear algebra and tensor contraction kernels.

use std::collections::BTreeSet;

use crate::kernels::decompose::{balanced, big, inv, load, solve, svdvals, times_pow2};
use crate::kernels::linalg::{matmul, matmul_raw};
use crate::kernels::reduce::fold;
use crate::kernels::typed::{Array, AsView, View};
use crate::kernels::walk::{broadcast_shape, broadcast_strides, unary};
use crate::layout::checked_count as count;
use crate::{Error, MAX_NDIM, Reduce, Result};

/// Matrix norm order for [`matrix_norm`] and [`cond`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MatrixNormOrd {
    Fro,
    Nuc,
    P1,
    Neg1,
    P2,
    Neg2,
    Inf,
    NegInf,
}

/// Complex-capable eigenvalue decomposition output from [`eig`].
#[derive(Clone, Debug, PartialEq)]
pub struct Eig {
    pub values_re: Array<f64>,
    pub values_im: Array<f64>,
    pub vectors_re: Array<f64>,
    pub vectors_im: Array<f64>,
    pub is_complex: bool,
}

/// Complex-capable eigenvalues output from [`eigvals`].
#[derive(Clone, Debug, PartialEq)]
pub struct EigVals {
    pub re: Array<f64>,
    pub im: Array<f64>,
    pub is_complex: bool,
}

/// Contraction optimization strategy for [`einsum`] and [`einsum_path`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EinsumOptimize {
    None,
    Greedy,
    Optimal,
}

/// Contraction path and formatted report from [`einsum_path`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EinsumPath {
    pub steps: Vec<Vec<usize>>,
    pub report: String,
}

/// Parsed Einstein summation specification.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EinsumSpec {
    pub inputs: Vec<Vec<usize>>,
    pub output: Vec<usize>,
    pub dim_sizes: Vec<usize>,
    pub label_chars: Vec<char>,
    pub input_strs: Vec<String>,
    pub output_str: String,
}

/// C-order element strides for `shape`.
fn c_strides(shape: &[usize]) -> Vec<isize> {
    let mut s = vec![1isize; shape.len()];
    let mut step = 1isize;
    for i in (0..shape.len()).rev() {
        s[i] = step;
        step *= shape[i] as isize;
    }
    s
}

/// Resolves a possibly negative axis against `ndim`.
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

/// Kronecker product of two arrays.
///
/// ```
/// # use numers::{Array, kron};
/// let a = Array::from_vec(vec![1, 2], &[2])?;
/// let b = Array::from_vec(vec![3, 4], &[2])?;
/// assert_eq!(kron(&a, &b)?.as_slice(), &[3, 4, 6, 8]);
/// # Ok::<(), numers::Error>(())
/// ```
pub fn kron<T: Reduce>(a: &impl AsView<T>, b: &impl AsView<T>) -> Result<Array<T>> {
    let (va, vb) = (a.as_view(), b.as_view());
    let nd = va.shape().len().max(vb.shape().len());
    if nd == 0 {
        let val = (*va.get(&[]).expect("0d")).multiply(*vb.get(&[]).expect("0d"));
        return Array::from_vec(vec![val], &[]);
    }
    let mut sa = vec![1usize; nd];
    let mut sb = vec![1usize; nd];
    let mut st_a = vec![0isize; nd];
    let mut st_b = vec![0isize; nd];
    let lead_a = nd - va.shape().len();
    let lead_b = nd - vb.shape().len();
    sa[lead_a..].copy_from_slice(va.shape());
    st_a[lead_a..].copy_from_slice(va.layout.strides());
    sb[lead_b..].copy_from_slice(vb.shape());
    st_b[lead_b..].copy_from_slice(vb.layout.strides());

    let mut out_shape = Vec::with_capacity(nd);
    for d in 0..nd {
        out_shape.push(sa[d].checked_mul(sb[d]).ok_or(Error::ShapeMismatch)?);
    }
    if count(&out_shape).is_none() {
        return Err(Error::LengthMismatch {
            data: 0,
            shape: usize::MAX,
        });
    }
    if out_shape.contains(&0) {
        return Array::zeros(&out_shape);
    }

    let out_strides = c_strides(&out_shape);
    let na: usize = sa.iter().product();
    let nb: usize = sb.iter().product();
    // SAFETY: views and fresh output buffer have valid non-overlapping bounds.
    Ok(unsafe {
        Array::build(&out_shape, |out, _| {
            if na <= nb {
                kron_outer_inner(&sa, va.ptr, &st_a, &sb, vb.ptr, &st_b, out, &out_strides, 1);
            } else {
                let mut a_in_out = vec![0isize; nd];
                for d in 0..nd {
                    a_in_out[d] = sb[d] as isize * out_strides[d];
                }
                kron_outer_inner(&sb, vb.ptr, &st_b, &sa, va.ptr, &st_a, out, &a_in_out, 0);
            }
        })
    })
}

#[allow(clippy::too_many_arguments)]
unsafe fn kron_outer_inner<T: Reduce>(
    outer_shape: &[usize],
    outer_ptr: *const T,
    outer_strides: &[isize],
    inner_shape: &[usize],
    inner_ptr: *const T,
    inner_strides: &[isize],
    out: *mut T,
    out_inner_strides: &[isize],
    outer_is_a: usize,
) {
    let nd = outer_shape.len();
    let total_outer: usize = outer_shape.iter().product();
    let out_full_strides = {
        let mut s = vec![0isize; nd];
        if outer_is_a == 1 {
            for d in 0..nd {
                s[d] = inner_shape[d] as isize * out_inner_strides[d];
            }
        } else {
            s.copy_from_slice(&c_strides(
                &(0..nd)
                    .map(|d| outer_shape[d] * inner_shape[d])
                    .collect::<Vec<_>>(),
            ));
        }
        s
    };
    let mut idx = vec![0usize; nd];
    for _ in 0..total_outer {
        let mut src_off = 0isize;
        let mut dst_off = 0isize;
        for d in 0..nd {
            src_off += idx[d] as isize * outer_strides[d];
            dst_off += idx[d] as isize * out_full_strides[d];
        }
        // SAFETY: offsets are within bounds of outer, inner, and fresh output.
        unsafe {
            let scalar = *outer_ptr.offset(src_off);
            unary(
                inner_shape,
                (inner_ptr, inner_strides),
                (out.offset(dst_off), out_inner_strides),
                |x| {
                    if outer_is_a == 1 {
                        scalar.multiply(x)
                    } else {
                        x.multiply(scalar)
                    }
                },
            );
        }
        for d in (0..nd).rev() {
            idx[d] += 1;
            if idx[d] < outer_shape[d] {
                break;
            }
            idx[d] = 0;
        }
    }
}

/// Tensor dot product along explicit axis lists `axes_a` and `axes_b`.
pub fn tensordot<T: Reduce>(
    a: &impl AsView<T>,
    b: &impl AsView<T>,
    axes_a: &[usize],
    axes_b: &[usize],
) -> Result<Array<T>> {
    let (va, vb) = (a.as_view(), b.as_view());
    let (nda, ndb) = (va.shape().len(), vb.shape().len());
    if axes_a.len() != axes_b.len() {
        return Err(Error::ShapeMismatch);
    }
    let mut used_a = vec![false; nda];
    let mut used_b = vec![false; ndb];
    for (&ax_a, &ax_b) in axes_a.iter().zip(axes_b) {
        if ax_a >= nda {
            return Err(Error::AxisOutOfRange {
                axis: ax_a,
                ndim: nda,
            });
        }
        if ax_b >= ndb {
            return Err(Error::AxisOutOfRange {
                axis: ax_b,
                ndim: ndb,
            });
        }
        if std::mem::replace(&mut used_a[ax_a], true) || std::mem::replace(&mut used_b[ax_b], true)
        {
            return Err(Error::NotAPermutation);
        }
        if va.shape()[ax_a] != vb.shape()[ax_b] {
            return Err(Error::ShapeMismatch);
        }
    }

    let free_a: Vec<usize> = (0..nda).filter(|&i| !used_a[i]).collect();
    let free_b: Vec<usize> = (0..ndb).filter(|&i| !used_b[i]).collect();
    let mut out_shape = Vec::with_capacity(free_a.len() + free_b.len());
    for &i in &free_a {
        out_shape.push(va.shape()[i]);
    }
    for &i in &free_b {
        out_shape.push(vb.shape()[i]);
    }
    if out_shape.len() > MAX_NDIM {
        return Err(Error::TooManyDims(out_shape.len()));
    }

    let m: usize = free_a.iter().map(|&i| va.shape()[i]).product();
    let k: usize = axes_a.iter().map(|&i| va.shape()[i]).product();
    let n: usize = free_b.iter().map(|&i| vb.shape()[i]).product();
    if m == 0 || n == 0 || k == 0 {
        return Array::zeros(&out_shape);
    }

    let mut perm_a = free_a;
    perm_a.extend_from_slice(axes_a);
    let mut perm_b = axes_b.to_vec();
    perm_b.extend_from_slice(&free_b);

    let a_mat = va.permute(&perm_a)?.to_array();
    let b_mat = vb.permute(&perm_b)?.to_array();
    let sa = [k as isize, 1];
    let sb = [n as isize, 1];
    let so = [n as isize, 1];
    // SAFETY: contiguous buffers of sizes m*k, k*n, and fresh m*n.
    let out_flat = unsafe {
        Array::build(&[m, n], |out, _| {
            matmul_raw(
                &[],
                [m, k, n],
                (a_mat.as_slice().as_ptr(), &sa),
                (b_mat.as_slice().as_ptr(), &sb),
                (out, &so),
            );
        })
    };
    out_flat.reshape(&out_shape)
}

/// Tensor dot product summing over the last `axes` axes of `a` and first `axes` axes of `b`.
pub fn tensordot_axes<T: Reduce>(
    a: &impl AsView<T>,
    b: &impl AsView<T>,
    axes: usize,
) -> Result<Array<T>> {
    let (nda, ndb) = (a.as_view().shape().len(), b.as_view().shape().len());
    if axes > nda || axes > ndb {
        return Err(Error::ShapeMismatch);
    }
    let axes_a: Vec<usize> = (nda - axes..nda).collect();
    let axes_b: Vec<usize> = (0..axes).collect();
    tensordot(a, b, &axes_a, &axes_b)
}

/// Vector dot product along `axis` with broadcasting over remaining dimensions.
pub fn vecdot<T: Reduce>(a: &impl AsView<T>, b: &impl AsView<T>, axis: isize) -> Result<Array<T>> {
    let (va, vb) = (a.as_view(), b.as_view());
    let (nda, ndb) = (va.shape().len(), vb.shape().len());
    if nda == 0 || ndb == 0 {
        return Err(Error::ShapeMismatch);
    }
    let ax_a = resolve_axis(axis, nda)?;
    let ax_b = resolve_axis(axis, ndb)?;
    let k = va.shape()[ax_a];
    if k != vb.shape()[ax_b] {
        return Err(Error::ShapeMismatch);
    }

    let move_last = |nd: usize, ax: usize| {
        let mut p: Vec<usize> = (0..nd).filter(|&i| i != ax).collect();
        p.push(ax);
        p
    };
    let pa = va.permute(&move_last(nda, ax_a))?;
    let pb = vb.permute(&move_last(ndb, ax_b))?;
    let (batch_buf, b_ndim) = broadcast_shape(&pa.shape()[..nda - 1], &pb.shape()[..ndb - 1])?;
    let out_shape = &batch_buf[..b_ndim];
    if k == 0 || out_shape.contains(&0) {
        return Array::zeros(out_shape);
    }

    let mut full_shape = out_shape.to_vec();
    full_shape.push(k);
    let ba = pa.broadcast_to(&full_shape)?;
    let bb = pb.broadcast_to(&full_shape)?;
    let mut out = Array::zeros(out_shape)?;
    let mut out_strides = c_strides(out_shape);
    out_strides.push(0);
    // SAFETY: `ba` and `bb` are valid broadcast views of `full_shape`; `out` is distinct memory.
    unsafe {
        let a_tup = (ba.ptr, ba.layout.strides());
        let b_tup = (bb.ptr, bb.layout.strides());
        let o_tup = (out.as_mut_slice().as_mut_ptr(), out_strides.as_slice());
        if T::FLOAT {
            fold::<16, T, T, T>(
                &full_shape,
                a_tup,
                b_tup,
                o_tup,
                T::multiply,
                T::add,
                usize::MAX,
                usize::MAX,
            );
        } else {
            fold::<1, T, T, T>(
                &full_shape,
                a_tup,
                b_tup,
                o_tup,
                T::multiply,
                T::add,
                usize::MAX,
                usize::MAX,
            );
        }
    }
    Ok(out)
}

/// Matrix-vector product `(..., m, n) @ (..., n) -> (..., m)`.
pub fn matvec<T: Reduce>(a: &impl AsView<T>, b: &impl AsView<T>) -> Result<Array<T>> {
    let (va, vb) = (a.as_view(), b.as_view());
    let (nda, ndb) = (va.shape().len(), vb.shape().len());
    if nda < 2 || ndb < 1 {
        return Err(Error::ShapeMismatch);
    }
    let (m, k) = (va.shape()[nda - 2], va.shape()[nda - 1]);
    if k != vb.shape()[ndb - 1] {
        return Err(Error::ShapeMismatch);
    }
    let (batch_buf, b_ndim) = broadcast_shape(&va.shape()[..nda - 2], &vb.shape()[..ndb - 1])?;
    let batch = &batch_buf[..b_ndim];
    let mut out_shape = batch.to_vec();
    out_shape.push(m);
    if m == 0 || k == 0 || batch.contains(&0) {
        return Array::zeros(&out_shape);
    }

    let sa_batch = broadcast_strides(
        &va.shape()[..nda - 2],
        &va.layout.strides()[..nda - 2],
        batch,
    )?;
    let sb_batch = broadcast_strides(
        &vb.shape()[..ndb - 1],
        &vb.layout.strides()[..ndb - 1],
        batch,
    )?;
    let mut sa = sa_batch[..b_ndim].to_vec();
    sa.extend_from_slice(&va.layout.strides()[nda - 2..]);
    let mut sb = sb_batch[..b_ndim].to_vec();
    sb.push(vb.layout.strides()[ndb - 1]);
    sb.push(0);
    let mut so = c_strides(&out_shape);
    so.push(1);

    // SAFETY: views and strides cover valid elements; output is freshly allocated.
    Ok(unsafe {
        Array::build(&out_shape, |out, _| {
            matmul_raw(batch, [m, k, 1], (va.ptr, &sa), (vb.ptr, &sb), (out, &so));
        })
    })
}

/// Vector-matrix product `(..., n) @ (..., n, m) -> (..., m)`.
pub fn vecmat<T: Reduce>(a: &impl AsView<T>, b: &impl AsView<T>) -> Result<Array<T>> {
    let (va, vb) = (a.as_view(), b.as_view());
    let (nda, ndb) = (va.shape().len(), vb.shape().len());
    if nda < 1 || ndb < 2 {
        return Err(Error::ShapeMismatch);
    }
    let (k, n) = (vb.shape()[ndb - 2], vb.shape()[ndb - 1]);
    if va.shape()[nda - 1] != k {
        return Err(Error::ShapeMismatch);
    }
    let (batch_buf, b_ndim) = broadcast_shape(&va.shape()[..nda - 1], &vb.shape()[..ndb - 2])?;
    let batch = &batch_buf[..b_ndim];
    let mut out_shape = batch.to_vec();
    out_shape.push(n);
    if n == 0 || k == 0 || batch.contains(&0) {
        return Array::zeros(&out_shape);
    }

    let sa_batch = broadcast_strides(
        &va.shape()[..nda - 1],
        &va.layout.strides()[..nda - 1],
        batch,
    )?;
    let sb_batch = broadcast_strides(
        &vb.shape()[..ndb - 2],
        &vb.layout.strides()[..ndb - 2],
        batch,
    )?;
    let mut sa = sa_batch[..b_ndim].to_vec();
    sa.push(0);
    sa.push(va.layout.strides()[nda - 1]);
    let mut sb = sb_batch[..b_ndim].to_vec();
    sb.extend_from_slice(&vb.layout.strides()[ndb - 2..]);
    let mut so = Vec::with_capacity(b_ndim + 2);
    let out_c = c_strides(&out_shape);
    so.extend_from_slice(&out_c[..b_ndim]);
    so.push(n as isize);
    so.push(1);

    // SAFETY: views and strides cover valid elements; output is freshly allocated.
    Ok(unsafe {
        Array::build(&out_shape, |out, _| {
            matmul_raw(batch, [1, k, n], (va.ptr, &sa), (vb.ptr, &sb), (out, &so));
        })
    })
}

/// Raises a square matrix (or stack of matrices) to a non-negative integer power `n`.
pub fn matrix_power<T: Reduce>(a: &impl AsView<T>, n: u64) -> Result<Array<T>>
where
    u8: crate::Cast<T>,
{
    let va = a.as_view();
    let shape = va.shape();
    let nd = shape.len();
    if nd < 2 || shape[nd - 2] != shape[nd - 1] {
        return Err(Error::ShapeMismatch);
    }
    let m = shape[nd - 1];
    if n == 0 {
        let mut out = Array::<T>::zeros(shape)?;
        let batch_count: usize = shape[..nd - 2].iter().product();
        let stride_m = m * m;
        let one = <u8 as crate::Cast<T>>::cast(1);
        let data = out.as_mut_slice();
        for b in 0..batch_count {
            let base = b * stride_m;
            for i in 0..m {
                data[base + i * m + i] = one;
            }
        }
        return Ok(out);
    }
    if n == 1 {
        return Ok(va.to_array());
    }
    let mut base = va.to_array();
    let mut exp = n;
    let mut acc: Option<Array<T>> = None;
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
    Ok(acc.expect("n > 1"))
}

/// Batched matrix inverse of `(..., M, M)`.
pub fn inv_batched(a: &impl AsView<f64>) -> Result<Array<f64>> {
    let va = a.as_view();
    let shape = va.shape();
    let nd = shape.len();
    if nd < 2 || shape[nd - 2] != shape[nd - 1] {
        return Err(Error::ShapeMismatch);
    }
    if nd == 2 {
        return inv(&va);
    }
    let m = shape[nd - 1];
    let batch = &shape[..nd - 2];
    if m == 0 || batch.contains(&0) {
        return Array::zeros(shape);
    }
    let mat_len = m * m;
    let contiguous = va.to_array();
    let batch_count: usize = batch.iter().product();
    let mut out = Vec::with_capacity(batch_count * mat_len);
    for b in 0..batch_count {
        let slice = &contiguous.as_slice()[b * mat_len..(b + 1) * mat_len];
        // SAFETY: `slice` holds `m*m` elements in C order.
        let sub = unsafe { View::from_raw_parts(slice.as_ptr(), &[m, m], &[m as isize, 1]) }?;
        let inv_sub = inv(&sub)?;
        out.extend_from_slice(inv_sub.as_slice());
    }
    Array::from_vec(out, shape)
}

/// Raises a square matrix (or stack) to a negative integer power `n < 0`.
pub fn matrix_power_neg(a: &impl AsView<f64>, n: i64) -> Result<Array<f64>> {
    if n >= 0 {
        return matrix_power(a, n as u64);
    }
    let a_inv = inv_batched(a)?;
    matrix_power(&a_inv, n.unsigned_abs())
}

/// Matrix product of two or more arrays using optimal parenthesization.
pub fn multi_dot<T: Reduce>(arrays: &[View<T>]) -> Result<Array<T>> {
    if arrays.len() < 2 {
        return Err(Error::Empty);
    }
    let k = arrays.len();
    let first_1d = arrays[0].shape().len() == 1;
    let last_1d = arrays[k - 1].shape().len() == 1;
    let mut dims = Vec::with_capacity(k + 1);
    let mut mats: Vec<View<T>> = Vec::with_capacity(k);

    for (i, &v) in arrays.iter().enumerate() {
        let sh = v.shape();
        let (r, c, mv) = match (i, sh.len()) {
            (0, 1) => (1, sh[0], v.with_axis(0)?),
            (j, 1) if j == k - 1 => (sh[0], 1, v.with_axis(1)?),
            (_, 2) => (sh[0], sh[1], v),
            _ => return Err(Error::ShapeMismatch),
        };
        if i == 0 {
            dims.push(r);
        } else if *dims.last().unwrap() != r {
            return Err(Error::ShapeMismatch);
        }
        dims.push(c);
        mats.push(mv);
    }

    // Matrix chain DP.
    let mut cost = vec![vec![0u128; k]; k];
    let mut split = vec![vec![0usize; k]; k];
    for len in 2..=k {
        for i in 0..=k - len {
            let j = i + len - 1;
            cost[i][j] = u128::MAX;
            for mid in i..j {
                let c = cost[i][mid]
                    .saturating_add(cost[mid + 1][j])
                    .saturating_add(dims[i] as u128 * dims[mid + 1] as u128 * dims[j + 1] as u128);
                if c < cost[i][j] {
                    cost[i][j] = c;
                    split[i][j] = mid;
                }
            }
        }
    }

    fn eval<T: Reduce>(
        mats: &[View<T>],
        split: &[Vec<usize>],
        i: usize,
        j: usize,
    ) -> Result<Array<T>> {
        if i == j {
            return Ok(mats[i].to_array());
        }
        let mid = split[i][j];
        let left = eval(mats, split, i, mid)?;
        let right = eval(mats, split, mid + 1, j)?;
        matmul(&left, &right)
    }

    let res = eval(&mats, &split, 0, k - 1)?;
    let mut sh = res.shape().to_vec();
    if first_1d {
        sh.remove(0);
    }
    if last_1d {
        sh.pop();
    }
    res.reshape(&sh)
}

/// Matrix norm over the last 2 axes (`ord` in `Fro`, `Nuc`, `1`, `-1`, `2`, `-2`, `Inf`, `-Inf`).
pub fn matrix_norm(a: &impl AsView<f64>, ord: MatrixNormOrd) -> Result<Array<f64>> {
    let va = a.as_view();
    let shape = va.shape();
    let nd = shape.len();
    if nd < 2 {
        return Err(Error::ShapeMismatch);
    }
    let (m, n) = (shape[nd - 2], shape[nd - 1]);
    let batch = &shape[..nd - 2];
    let batch_count: usize = batch.iter().product();
    if batch.contains(&0) {
        return Array::zeros(batch);
    }
    let empty_min = matches!(
        (ord, m, n),
        (MatrixNormOrd::Neg1, _, 0)
            | (MatrixNormOrd::NegInf, 0, _)
            | (MatrixNormOrd::Neg2, 0, _)
            | (MatrixNormOrd::Neg2, _, 0)
    );
    if empty_min {
        return Err(Error::Empty);
    }

    let contiguous = va.to_array();
    let data = contiguous.as_slice();
    let mat_len = m * n;
    let mut out = Vec::with_capacity(batch_count);

    for b in 0..batch_count {
        let mat = &data[b * mat_len..(b + 1) * mat_len];
        let val = if m == 0 || n == 0 {
            0.0
        } else {
            match ord {
                MatrixNormOrd::Fro => mat.iter().map(|&x| x * x).sum::<f64>().sqrt(),
                MatrixNormOrd::P1 => (0..n)
                    .map(|j| (0..m).map(|i| mat[i * n + j].abs()).sum::<f64>())
                    .fold(0.0, f64::max),
                MatrixNormOrd::Neg1 => (0..n)
                    .map(|j| (0..m).map(|i| mat[i * n + j].abs()).sum::<f64>())
                    .fold(f64::INFINITY, f64::min),
                MatrixNormOrd::Inf => (0..m)
                    .map(|i| (0..n).map(|j| mat[i * n + j].abs()).sum::<f64>())
                    .fold(0.0, f64::max),
                MatrixNormOrd::NegInf => (0..m)
                    .map(|i| (0..n).map(|j| mat[i * n + j].abs()).sum::<f64>())
                    .fold(f64::INFINITY, f64::min),
                MatrixNormOrd::Nuc | MatrixNormOrd::P2 | MatrixNormOrd::Neg2 => {
                    // SAFETY: `mat` has `m * n` elements in C order.
                    let sub =
                        unsafe { View::from_raw_parts(mat.as_ptr(), &[m, n], &[n as isize, 1]) }?;
                    let s = svdvals(&sub)?;
                    let sv = s.as_slice();
                    match ord {
                        MatrixNormOrd::Nuc => sv.iter().sum(),
                        MatrixNormOrd::P2 => sv.first().copied().unwrap_or(0.0),
                        MatrixNormOrd::Neg2 => sv.last().copied().unwrap_or(0.0),
                        _ => unreachable!(),
                    }
                }
            }
        };
        out.push(val);
    }
    Array::from_vec(out, batch)
}

/// Vector norm over `axes` (unique indices in `0..ndim`).
pub fn vector_norm(a: &impl AsView<f64>, axes: &[usize], ord: f64) -> Result<Array<f64>> {
    if ord.is_nan() {
        return Err(Error::InvalidValue);
    }
    let va = a.as_view();
    let shape = va.shape();
    let nd = shape.len();
    let mut reduced = vec![false; nd];
    for &ax in axes {
        if ax >= nd {
            return Err(Error::AxisOutOfRange { axis: ax, ndim: nd });
        }
        if std::mem::replace(&mut reduced[ax], true) {
            return Err(Error::NotAPermutation);
        }
    }

    let kept: Vec<usize> = (0..nd).filter(|&i| !reduced[i]).collect();
    let out_shape: Vec<usize> = kept.iter().map(|&i| shape[i]).collect();
    let red_count: usize = axes.iter().map(|&i| shape[i]).product();
    if red_count == 0 && (ord == f64::NEG_INFINITY || (ord < 0.0 && ord.is_finite())) {
        return Err(Error::Empty);
    }
    if out_shape.contains(&0) {
        return Array::zeros(&out_shape);
    }

    let mut perm = kept;
    perm.extend_from_slice(axes);
    let ordered = va.permute(&perm)?.to_array();
    let data = ordered.as_slice();
    let out_count: usize = out_shape.iter().product();
    let mut out = Vec::with_capacity(out_count);

    for b in 0..out_count {
        let slice = if red_count == 0 {
            &[]
        } else {
            &data[b * red_count..(b + 1) * red_count]
        };
        let val = if slice.is_empty() {
            0.0
        } else if ord == 2.0 {
            slice.iter().map(|&x| x * x).sum::<f64>().sqrt()
        } else if ord == 1.0 {
            slice.iter().map(|&x| x.abs()).sum::<f64>()
        } else if ord == 0.0 {
            slice.iter().filter(|&&x| x != 0.0).count() as f64
        } else if ord == f64::INFINITY {
            slice.iter().map(|&x| x.abs()).fold(0.0, f64::max)
        } else if ord == f64::NEG_INFINITY {
            slice.iter().map(|&x| x.abs()).fold(f64::INFINITY, f64::min)
        } else {
            if ord < 0.0 && slice.contains(&0.0) {
                return Err(Error::InvalidValue);
            }
            slice
                .iter()
                .map(|&x| x.abs().powf(ord))
                .sum::<f64>()
                .powf(1.0 / ord)
        };
        out.push(val);
    }
    Array::from_vec(out, &out_shape)
}

/// Condition number of a matrix (or stack of matrices) using norm `p` (`None` => `P2`).
pub fn cond(a: &impl AsView<f64>, p: Option<MatrixNormOrd>) -> Result<Array<f64>> {
    let va = a.as_view();
    let shape = va.shape();
    let nd = shape.len();
    if nd < 2 {
        return Err(Error::ShapeMismatch);
    }
    let (m, n) = (shape[nd - 2], shape[nd - 1]);
    if m == 0 || n == 0 {
        return Err(Error::Empty);
    }
    let ord = p.unwrap_or(MatrixNormOrd::P2);
    if !matches!(ord, MatrixNormOrd::P2 | MatrixNormOrd::Neg2) && m != n {
        return Err(Error::ShapeMismatch);
    }
    let batch = &shape[..nd - 2];
    if batch.contains(&0) {
        return Array::zeros(batch);
    }

    let contiguous = va.to_array();
    let data = contiguous.as_slice();
    let mat_len = m * n;
    let batch_count: usize = batch.iter().product();
    let mut out = Vec::with_capacity(batch_count);

    for b in 0..batch_count {
        let mat = &data[b * mat_len..(b + 1) * mat_len];
        // SAFETY: `mat` has `m * n` elements in C order.
        let sub = unsafe { View::from_raw_parts(mat.as_ptr(), &[m, n], &[n as isize, 1]) }?;
        let val = match ord {
            MatrixNormOrd::P2 => {
                let s = svdvals(&sub)?;
                let (s_max, s_min) = (
                    *s.as_slice().first().unwrap(),
                    *s.as_slice().last().unwrap(),
                );
                if s_min == 0.0 {
                    f64::INFINITY
                } else {
                    s_max / s_min
                }
            }
            MatrixNormOrd::Neg2 => {
                let s = svdvals(&sub)?;
                let (s_max, s_min) = (
                    *s.as_slice().first().unwrap(),
                    *s.as_slice().last().unwrap(),
                );
                if s_max == 0.0 {
                    f64::INFINITY
                } else {
                    s_min / s_max
                }
            }
            other => match inv(&sub) {
                Ok(a_inv) => {
                    let n1 = matrix_norm(&sub, other)?.into_vec()[0];
                    let n2 = matrix_norm(&a_inv, other)?.into_vec()[0];
                    n1 * n2
                }
                Err(Error::Singular) => f64::INFINITY,
                Err(e) => return Err(e),
            },
        };
        out.push(val);
    }
    Array::from_vec(out, batch)
}

/// Eigenvalues and right eigenvectors of a real square matrix (or batch of square matrices).
pub fn eig(a: &impl AsView<f64>) -> Result<Eig> {
    // SAFETY: inputs are only read inside `par::faer`.
    unsafe {
        crate::kernels::par::faer(big(a), || {
            let va = a.as_view();
            let shape = va.shape();
            let nd = shape.len();
            if nd < 2 || shape[nd - 2] != shape[nd - 1] {
                return Err(Error::ShapeMismatch);
            }
            let m = shape[nd - 1];
            let batch = &shape[..nd - 2];
            let mut val_shape = batch.to_vec();
            val_shape.push(m);
            let vec_shape = shape;
            if m == 0 || batch.contains(&0) {
                return Ok(Eig {
                    values_re: Array::zeros(&val_shape)?,
                    values_im: Array::zeros(&val_shape)?,
                    vectors_re: Array::zeros(vec_shape)?,
                    vectors_im: Array::zeros(vec_shape)?,
                    is_complex: false,
                });
            }

            let contiguous = va.to_array();
            let data = contiguous.as_slice();
            let mat_len = m * m;
            let batch_count: usize = batch.iter().product();
            let mut values_re = Vec::with_capacity(batch_count * m);
            let mut values_im = Vec::with_capacity(batch_count * m);
            let mut vectors_re = Vec::with_capacity(batch_count * mat_len);
            let mut vectors_im = Vec::with_capacity(batch_count * mat_len);
            let mut is_complex = false;

            for b in 0..batch_count {
                let slice = &data[b * mat_len..(b + 1) * mat_len];
                let sub = View::from_raw_parts(slice.as_ptr(), &[m, m], &[m as isize, 1])?;
                let (mat, scale) = balanced(load(sub)?);
                let evd = mat.eigen().map_err(|_| Error::NoConvergence)?;
                for w in evd.S().column_vector().iter() {
                    let im = times_pow2(w.im, scale);
                    if im != 0.0 {
                        is_complex = true;
                    }
                    values_re.push(times_pow2(w.re, scale));
                    values_im.push(im);
                }
                let u = evd.U();
                // Normalize columns to unit Euclidean norm to match NumPy's eigenvector convention.
                let mut col_norms = vec![1.0; m];
                for (j, col_norm) in col_norms.iter_mut().enumerate().take(m) {
                    let mut n2 = 0.0;
                    for i in 0..m {
                        let c = u.get(i, j);
                        n2 += c.re * c.re + c.im * c.im;
                    }
                    let nrm = n2.sqrt();
                    if nrm > 0.0 {
                        *col_norm = nrm;
                    }
                }
                for i in 0..m {
                    for (j, &col_norm) in col_norms.iter().enumerate().take(m) {
                        let c = u.get(i, j);
                        let inv_n = 1.0 / col_norm;
                        vectors_re.push(c.re * inv_n);
                        vectors_im.push(c.im * inv_n);
                    }
                }
            }

            Ok(Eig {
                values_re: Array::from_vec(values_re, &val_shape)?,
                values_im: Array::from_vec(values_im, &val_shape)?,
                vectors_re: Array::from_vec(vectors_re, vec_shape)?,
                vectors_im: Array::from_vec(vectors_im, vec_shape)?,
                is_complex,
            })
        })
    }
}

/// Eigenvalues of a real square matrix (or batch of square matrices).
pub fn eigvals(a: &impl AsView<f64>) -> Result<EigVals> {
    // SAFETY: inputs are only read inside `par::faer`.
    unsafe {
        crate::kernels::par::faer(big(a), || {
            let va = a.as_view();
            let shape = va.shape();
            let nd = shape.len();
            if nd < 2 || shape[nd - 2] != shape[nd - 1] {
                return Err(Error::ShapeMismatch);
            }
            let m = shape[nd - 1];
            let batch = &shape[..nd - 2];
            let mut val_shape = batch.to_vec();
            val_shape.push(m);
            if m == 0 || batch.contains(&0) {
                return Ok(EigVals {
                    re: Array::zeros(&val_shape)?,
                    im: Array::zeros(&val_shape)?,
                    is_complex: false,
                });
            }

            let contiguous = va.to_array();
            let data = contiguous.as_slice();
            let mat_len = m * m;
            let batch_count: usize = batch.iter().product();
            let mut re = Vec::with_capacity(batch_count * m);
            let mut im = Vec::with_capacity(batch_count * m);
            let mut is_complex = false;

            for b in 0..batch_count {
                let slice = &data[b * mat_len..(b + 1) * mat_len];
                let sub = View::from_raw_parts(slice.as_ptr(), &[m, m], &[m as isize, 1])?;
                let (mat, scale) = balanced(load(sub)?);
                let ws = mat.eigenvalues().map_err(|_| Error::NoConvergence)?;
                for w in ws {
                    let w_im = times_pow2(w.im, scale);
                    if w_im != 0.0 {
                        is_complex = true;
                    }
                    re.push(times_pow2(w.re, scale));
                    im.push(w_im);
                }
            }

            Ok(EigVals {
                re: Array::from_vec(re, &val_shape)?,
                im: Array::from_vec(im, &val_shape)?,
                is_complex,
            })
        })
    }
}

/// Inverse of an N-dimensional tensor across its first `ind` axes (`ind > 0`).
pub fn tensorinv(a: &impl AsView<f64>, ind: usize) -> Result<Array<f64>> {
    let va = a.as_view();
    let old_shape = va.shape();
    if ind == 0 || ind > old_shape.len() || old_shape.contains(&0) {
        return Err(Error::ShapeMismatch);
    }
    let prod_left: usize = old_shape[..ind].iter().product();
    let prod_right: usize = old_shape[ind..].iter().product();
    if prod_left != prod_right {
        return Err(Error::ShapeMismatch);
    }
    let mat = va.to_array().reshape(&[prod_left, prod_right])?;
    let inverted = inv(&mat)?;
    let mut out_shape = Vec::with_capacity(old_shape.len());
    out_shape.extend_from_slice(&old_shape[ind..]);
    out_shape.extend_from_slice(&old_shape[..ind]);
    inverted.reshape(&out_shape)
}

/// Solves tensor equation `a x = b`, moving optional `axes` of `a` to the end first.
pub fn tensorsolve(
    a: &impl AsView<f64>,
    b: &impl AsView<f64>,
    axes: Option<&[isize]>,
) -> Result<Array<f64>> {
    let (va, vb) = (a.as_view(), b.as_view());
    let nda = va.shape().len();
    let a_perm = if let Some(ax_list) = axes {
        let mut resolved = Vec::with_capacity(ax_list.len());
        let mut seen = vec![false; nda];
        for &ax in ax_list {
            let r = resolve_axis(ax, nda)?;
            if std::mem::replace(&mut seen[r], true) {
                return Err(Error::NotAPermutation);
            }
            resolved.push(r);
        }
        let mut perm: Vec<usize> = (0..nda).filter(|&i| !seen[i]).collect();
        perm.extend(resolved);
        va.permute(&perm)?
    } else {
        va
    };
    let shape_a = a_perm.shape();
    let shape_b = vb.shape();
    let ndb = shape_b.len();
    if ndb > shape_a.len() || &shape_a[..ndb] != shape_b {
        return Err(Error::ShapeMismatch);
    }
    let out_shape = &shape_a[ndb..];
    let prod_b: usize = shape_b.iter().product();
    let prod_x: usize = out_shape.iter().product();
    if prod_b != prod_x || prod_b == 0 {
        return Err(Error::ShapeMismatch);
    }
    let a_mat = a_perm.to_array().reshape(&[prod_b, prod_x])?;
    let b_vec = vb.to_array().reshape(&[prod_b])?;
    let sol = solve(&a_mat, &b_vec)?;
    sol.reshape(out_shape)
}

// =========================================================================
// Einstein summation (`einsum` and `einsum_path`)
// =========================================================================

fn parse_term_chars(term: &str) -> Result<(Vec<char>, Vec<char>, bool)> {
    let mut left = Vec::new();
    let mut right = Vec::new();
    let mut saw_ellipsis = false;
    let bytes = term.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let c = bytes[i] as char;
        if c == ' ' || c == '\t' {
            i += 1;
            continue;
        }
        if c == '.' {
            if bytes.get(i..i + 3) != Some(b"...") || saw_ellipsis {
                return Err(Error::InvalidValue);
            }
            saw_ellipsis = true;
            i += 3;
            continue;
        }
        if !c.is_ascii_alphabetic() {
            return Err(Error::InvalidValue);
        }
        if saw_ellipsis {
            right.push(c);
        } else {
            left.push(c);
        }
        i += 1;
    }
    Ok((left, right, saw_ellipsis))
}

/// Parses an explicit or implicit subscript string against `shapes`.
pub fn parse_subscripts(subscripts: &str, shapes: &[&[usize]]) -> Result<EinsumSpec> {
    let (lhs, rhs_opt) = match subscripts.split_once("->") {
        Some((l, r)) => {
            if r.contains("->") {
                return Err(Error::InvalidValue);
            }
            (l, Some(r))
        }
        None => (subscripts, None),
    };
    let terms: Vec<&str> = lhs.split(',').collect();
    if terms.len() != shapes.len() || terms.is_empty() {
        return Err(Error::ShapeMismatch);
    }

    let mut parsed_terms = Vec::with_capacity(terms.len());
    let mut ell_shapes: Vec<&[usize]> = Vec::new();
    let mut max_ell = 0usize;
    for (t, &sh) in terms.iter().zip(shapes) {
        let (l, r, has_ell) = parse_term_chars(t)?;
        let explicit_len = l.len() + r.len();
        if has_ell {
            if sh.len() < explicit_len {
                return Err(Error::ShapeMismatch);
            }
            let ell_nd = sh.len() - explicit_len;
            max_ell = max_ell.max(ell_nd);
            ell_shapes.push(&sh[l.len()..l.len() + ell_nd]);
        } else {
            if sh.len() != explicit_len {
                return Err(Error::ShapeMismatch);
            }
            ell_shapes.push(&[]);
        }
        parsed_terms.push((l, r, has_ell));
    }

    // Broadcast ellipsis dimensions across all terms with `...`.
    let mut ell_dims = vec![1usize; max_ell];
    for es in &ell_shapes {
        let lead = max_ell - es.len();
        for (d, &sz) in ell_dims[lead..].iter_mut().zip(*es) {
            if *d == 1 {
                *d = sz;
            } else if sz != 1 && sz != *d {
                return Err(Error::ShapeMismatch);
            }
        }
    }

    // Assign label IDs: first `max_ell` IDs for ellipsis dims, then ASCII letters in appearance order.
    let mut dim_sizes = ell_dims;
    let mut label_chars = vec!['.'; max_ell];
    let mut char_to_id = [usize::MAX; 128];
    let mut char_counts = [0usize; 128];
    let mut inputs = Vec::with_capacity(shapes.len());
    let mut input_strs = Vec::with_capacity(shapes.len());

    for (idx, ((l, r, has_ell), &sh)) in parsed_terms.iter().zip(shapes).enumerate() {
        let ell_nd = ell_shapes[idx].len();
        let ell_offset = max_ell - ell_nd;
        let mut ids = Vec::with_capacity(l.len() + ell_nd + r.len());
        let mut s = String::new();
        for (pos, &ch) in l.iter().enumerate() {
            let sz = sh[pos];
            let id = intern_char_label(ch, sz, &mut char_to_id, &mut dim_sizes, &mut label_chars)?;
            char_counts[ch as usize] += 1;
            ids.push(id);
            s.push(ch);
        }
        if *has_ell {
            s.push_str("...");
            for (d, &sz) in ell_shapes[idx].iter().enumerate().take(ell_nd) {
                let id = ell_offset + d;
                if sz != 1 && dim_sizes[id] != 1 && sz != dim_sizes[id] {
                    return Err(Error::ShapeMismatch);
                }
                ids.push(id);
            }
        }
        for (pos, &ch) in r.iter().enumerate() {
            let sz = sh[l.len() + ell_nd + pos];
            let id = intern_char_label(ch, sz, &mut char_to_id, &mut dim_sizes, &mut label_chars)?;
            char_counts[ch as usize] += 1;
            ids.push(id);
            s.push(ch);
        }
        inputs.push(ids);
        input_strs.push(s);
    }

    let mut output = Vec::new();
    let mut output_str = String::new();
    if let Some(rhs) = rhs_opt {
        let (rl, rr, r_ell) = parse_term_chars(rhs)?;
        if !r_ell && max_ell > 0 {
            return Err(Error::ShapeMismatch);
        }
        let mut seen_out = vec![false; dim_sizes.len()];
        for &ch in &rl {
            let id = char_to_id[ch as usize];
            if id == usize::MAX || std::mem::replace(&mut seen_out[id], true) {
                return Err(Error::InvalidValue);
            }
            output.push(id);
            output_str.push(ch);
        }
        if r_ell {
            output_str.push_str("...");
            for id in 0..max_ell {
                output.push(id);
            }
        }
        for &ch in &rr {
            let id = char_to_id[ch as usize];
            if id == usize::MAX || std::mem::replace(&mut seen_out[id], true) {
                return Err(Error::InvalidValue);
            }
            output.push(id);
            output_str.push(ch);
        }
    } else {
        if max_ell > 0 {
            output_str.push_str("...");
            output.extend(0..max_ell);
        }
        for code in 0..128u8 {
            if char_counts[code as usize] == 1 {
                output.push(char_to_id[code as usize]);
                output_str.push(code as char);
            }
        }
    }

    Ok(EinsumSpec {
        inputs,
        output,
        dim_sizes,
        label_chars,
        input_strs,
        output_str,
    })
}

fn intern_char_label(
    ch: char,
    size: usize,
    char_to_id: &mut [usize; 128],
    dim_sizes: &mut Vec<usize>,
    label_chars: &mut Vec<char>,
) -> Result<usize> {
    let code = ch as usize;
    if code >= 128 {
        return Err(Error::InvalidValue);
    }
    let id = char_to_id[code];
    if id == usize::MAX {
        let new_id = dim_sizes.len();
        char_to_id[code] = new_id;
        dim_sizes.push(size);
        label_chars.push(ch);
        Ok(new_id)
    } else {
        if dim_sizes[id] != size {
            return Err(Error::ShapeMismatch);
        }
        Ok(id)
    }
}

/// Computes a contraction path and summary report for `spec`, as NumPy's `einsum_path` does.
pub fn einsum_path(spec: &EinsumSpec, optimize: EinsumOptimize) -> EinsumPath {
    let n = spec.inputs.len();
    let sets: Vec<Labels> = spec
        .inputs
        .iter()
        .map(|x| x.iter().copied().collect())
        .collect();
    let output: Labels = spec.output.iter().copied().collect();
    let all: Labels = sets.iter().flatten().copied().collect();
    // The largest operand or output, counting a repeated label each time, bounds intermediates.
    let limit = spec
        .inputs
        .iter()
        .chain([&spec.output])
        .map(|x| size_of_labels(x, &spec.dim_sizes))
        .max()
        .unwrap_or(1);
    let steps = if optimize == EinsumOptimize::None || n <= 2 || all == output {
        vec![(0..n).collect()]
    } else if optimize == EinsumOptimize::Optimal {
        optimal_path(sets, &output, &spec.dim_sizes, limit)
    } else {
        greedy_path(sets, &output, &spec.dim_sizes, limit)
    };
    let naive_flops = estimate_total_flops(&spec.inputs, &spec.dim_sizes);
    let (opt_flops, largest) = if steps.len() == 1 {
        (naive_flops, 1)
    } else {
        eval_path_cost(spec, &steps)
    };
    let report = format_path_report(spec, &steps, naive_flops, opt_flops, largest);
    EinsumPath { steps, report }
}

type Labels = BTreeSet<usize>;

fn size_of_labels<'a>(labels: impl IntoIterator<Item = &'a usize>, dims: &[usize]) -> u128 {
    labels
        .into_iter()
        .fold(1, |n, &x| n.saturating_mul(dims[x] as u128))
}

/// NumPy's `_flop_count`.
fn flop_count(contracted: &Labels, inner: bool, terms: usize, dims: &[usize]) -> u128 {
    let factor = terms.saturating_sub(1).max(1) as u128 + inner as u128;
    size_of_labels(contracted, dims).saturating_mul(factor)
}

/// NumPy's `_find_contraction`: the labels of the result, the operands left with the result at
/// the end, whether any label goes away, and all labels of the contracted operands.
fn find_contraction(
    positions: &[usize],
    sets: &[Labels],
    output: &Labels,
) -> (Labels, Vec<Labels>, bool, Labels) {
    let mut contracted = Labels::new();
    let mut remain = output.clone();
    let mut rest = Vec::with_capacity(sets.len() + 1 - positions.len());
    for (i, set) in sets.iter().enumerate() {
        if positions.contains(&i) {
            contracted.extend(set);
        } else {
            remain.extend(set);
            rest.push(set.clone());
        }
    }
    let result: Labels = contracted.intersection(&remain).copied().collect();
    let removed = result.len() < contracted.len();
    rest.push(result.clone());
    (result, rest, removed, contracted)
}

fn estimate_total_flops(inputs: &[Vec<usize>], dim_sizes: &[usize]) -> f64 {
    let mut all = BTreeSet::new();
    for inp in inputs {
        for &id in inp {
            all.insert(id);
        }
    }
    let prod: f64 = all.into_iter().map(|id| dim_sizes[id] as f64).product();
    let mult = if inputs.len() > 1 {
        inputs.len() as f64 - 1.0
    } else {
        1.0
    };
    prod * mult
}

fn pair_result_indices(active: &[Vec<usize>], output: &[usize], i: usize, j: usize) -> Vec<usize> {
    let mut keep: BTreeSet<usize> = BTreeSet::new();
    for (k, inp) in active.iter().enumerate() {
        if k != i && k != j {
            keep.extend(inp.iter().copied());
        }
    }
    keep.extend(output.iter().copied());
    let mut res = Vec::new();
    let mut seen = BTreeSet::new();
    for &id in active[i].iter().chain(active[j].iter()) {
        if keep.contains(&id) && seen.insert(id) {
            res.push(id);
        }
    }
    res
}

fn pair_cost(
    active: &[Vec<usize>],
    output: &[usize],
    dim_sizes: &[usize],
    i: usize,
    j: usize,
) -> (f64, usize, Vec<usize>) {
    let res = pair_result_indices(active, output, i, j);
    let mut union: BTreeSet<usize> = BTreeSet::new();
    union.extend(active[i].iter().copied());
    union.extend(active[j].iter().copied());
    let flops: f64 = union.into_iter().map(|id| dim_sizes[id] as f64).product();
    let size: usize = res.iter().map(|&id| dim_sizes[id]).product();
    (flops, size, res)
}

/// A pair that `greedy_path` may contract: its sort key, positions and the operands after it.
type Candidate = ((i128, u128), (usize, usize), Vec<Labels>);

/// NumPy's `_greedy_path`, step for step, so ties fall the same way.
fn greedy_path(
    mut sets: Vec<Labels>,
    output: &Labels,
    dims: &[usize],
    limit: u128,
) -> Vec<Vec<usize>> {
    let n = sets.len();
    let everything: Vec<usize> = (0..n).collect();
    let (_, _, removed, contracted) = find_contraction(&everything, &sets, output);
    let naive = flop_count(&contracted, removed, n, dims);
    let parse = |(x, y): (usize, usize), sets: &[Labels], path_cost: u128| -> Option<Candidate> {
        let (result, rest, removed, contracted) = find_contraction(&[x, y], sets, output);
        let new_size = size_of_labels(&result, dims);
        if new_size > limit {
            return None;
        }
        let old = size_of_labels(&sets[x], dims) + size_of_labels(&sets[y], dims);
        let cost = flop_count(&contracted, removed, 2, dims);
        if path_cost + cost > naive {
            return None;
        }
        Some(((new_size as i128 - old as i128, cost), (x, y), rest))
    };
    let pairs = |n: usize| (0..n).flat_map(move |x| (x + 1..n).map(move |y| (x, y)));
    let mut todo: Vec<(usize, usize)> = pairs(n).collect();
    let mut known: Vec<Candidate> = Vec::new();
    let (mut path, mut path_cost) = (Vec::new(), 0);
    for _ in 1..n {
        for &(x, y) in &todo {
            // Outer products only when nothing else is left.
            if !sets[x].is_disjoint(&sets[y])
                && let Some(c) = parse((x, y), &sets, path_cost)
            {
                known.push(c);
            }
        }
        if known.is_empty() {
            known.extend(pairs(sets.len()).filter_map(|p| parse(p, &sets, path_cost)));
            if known.is_empty() {
                path.push((0..sets.len()).collect());
                break;
            }
        }
        let best = known.iter().min_by_key(|c| c.0).expect("not empty").clone();
        let (bx, by) = best.1;
        let result = best.2.last().expect("has the result").clone();
        // Keep the other candidates, renumbered for the operands after `best`.
        known = known
            .into_iter()
            .filter(|c| ![bx, by].contains(&c.1.0) && ![bx, by].contains(&c.1.1))
            .map(|(key, (x, y), mut rest)| {
                let at = |b: usize| b - (b > x) as usize - (b > y) as usize;
                rest.remove(at(by));
                rest.remove(at(bx));
                rest.insert(rest.len() - 1, result.clone());
                let at = |p: usize| p - (p > bx) as usize - (p > by) as usize;
                (key, (at(x), at(y)), rest)
            })
            .collect();
        sets = best.2;
        let last = sets.len() - 1;
        todo = (0..last).map(|i| (i, last)).collect();
        path.push(vec![bx, by]);
        path_cost += best.0.1;
    }
    path
}

/// NumPy's `_optimal_path`: every order of pairs whose intermediates fit in `limit`.
fn optimal_path(
    sets: Vec<Labels>,
    output: &Labels,
    dims: &[usize],
    limit: u128,
) -> Vec<Vec<usize>> {
    let n = sets.len();
    let mut full: Vec<(u128, Vec<Vec<usize>>, Vec<Labels>)> = vec![(0, Vec::new(), sets)];
    for done in 0..n - 1 {
        let left = n - done;
        let mut next = Vec::new();
        for (cost, positions, rest) in &full {
            for x in 0..left {
                for y in x + 1..left {
                    let (result, after, removed, contracted) =
                        find_contraction(&[x, y], rest, output);
                    if size_of_labels(&result, dims) > limit {
                        continue;
                    }
                    let total = cost + flop_count(&contracted, removed, 2, dims);
                    let mut steps = positions.clone();
                    steps.push(vec![x, y]);
                    next.push((total, steps, after));
                }
            }
        }
        if next.is_empty() {
            let mut path = full.into_iter().min_by_key(|r| r.0).expect("not empty").1;
            path.push((0..left).collect());
            return path;
        }
        full = next;
    }
    full.into_iter().min_by_key(|r| r.0).expect("not empty").1
}

fn eval_path_cost(spec: &EinsumSpec, steps: &[Vec<usize>]) -> (f64, usize) {
    let mut active = spec.inputs.clone();
    let mut total = 0.0;
    let mut largest = 1usize;
    for step in steps {
        if step.len() == 2 {
            let (i, j) = (step[0].min(step[1]), step[0].max(step[1]));
            let (flops, size, res) = pair_cost(&active, &spec.output, &spec.dim_sizes, i, j);
            total += flops;
            largest = largest.max(size);
            active.remove(j);
            active.remove(i);
            active.push(res);
        }
    }
    (total, largest)
}

fn format_path_report(
    spec: &EinsumSpec,
    steps: &[Vec<usize>],
    naive_flops: f64,
    opt_flops: f64,
    largest: usize,
) -> String {
    let full = format!("{}->{}", spec.input_strs.join(","), spec.output_str);
    let speedup = if opt_flops > 0.0 {
        naive_flops / opt_flops
    } else {
        1.0
    };
    let mut out = format!(
        "  Complete contraction:  {full}\n     Optimized FLOP count:  {opt_flops:.3e}\n   Theoretical speedup:  {speedup:.3}\n  Largest intermediate:  {:.3e} elements",
        largest as f64
    );
    for (k, step) in steps.iter().enumerate() {
        out.push_str(&format!("\n  step {k}: {step:?}"));
    }
    out
}

/// Evaluates an Einstein summation over `operands` according to `spec`.
pub fn einsum<T: Reduce>(
    spec: &EinsumSpec,
    operands: &[View<T>],
    optimize: EinsumOptimize,
) -> Result<Array<T>> {
    if operands.len() != spec.inputs.len() {
        return Err(Error::ShapeMismatch);
    }
    let path = einsum_path(spec, optimize);
    let mut active: Vec<(Array<T>, Vec<usize>)> = Vec::with_capacity(operands.len());
    for (&op, labels) in operands.iter().zip(&spec.inputs) {
        let clean = collapse_single_operand(op, labels, &spec.dim_sizes)?;
        active.push(clean);
    }

    for step in &path.steps {
        // The operands of a step go out, their contraction comes in at the end.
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
            group.insert(0, contract_pair(a, b, &keep)?);
        }
        active.extend(group);
    }

    let (arr, labels) = active.pop().expect("non-empty operands");
    finalize_output(arr, &labels, &spec.output, &spec.dim_sizes)
}

/// Collapses repeated indices (diagonal) and broadcasts size-1 ellipsis dims if needed.
fn collapse_single_operand<T: Reduce>(
    v: View<T>,
    labels: &[usize],
    dim_sizes: &[usize],
) -> Result<(Array<T>, Vec<usize>)> {
    // Check if any label repeats or needs ellipsis broadcast.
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
    let mut broadcast_shape_target = Vec::with_capacity(unique_labels.len());
    let mut needs_broadcast = false;
    for (pos, &lbl) in unique_labels.iter().enumerate() {
        let target_sz = dim_sizes[lbl];
        let src_sz = v.shape()[groups[pos][0]];
        if src_sz != target_sz {
            if src_sz == 1 {
                needs_broadcast = true;
            } else {
                return Err(Error::ShapeMismatch);
            }
        }
        broadcast_shape_target.push(target_sz);
    }

    if !has_repeats {
        let arr = if needs_broadcast {
            v.broadcast_to(&broadcast_shape_target)?.to_array()
        } else {
            v.to_array()
        };
        return Ok((arr, unique_labels));
    }

    // Extract diagonal across repeated axes by walking the unique dimensions.
    let out_shape: Vec<usize> = unique_labels.iter().map(|&l| dim_sizes[l]).collect();
    if out_shape.contains(&0) {
        return Ok((Array::zeros(&out_shape)?, unique_labels));
    }
    let src_strides = v.layout.strides();
    let mut diag_strides = Vec::with_capacity(unique_labels.len());
    for (pos, g) in groups.iter().enumerate() {
        let lbl = unique_labels[pos];
        if v.shape()[g[0]] != dim_sizes[lbl] {
            // Broadcasted size-1 ellipsis dimension.
            diag_strides.push(0);
        } else {
            let s: isize = g.iter().map(|&ax| src_strides[ax]).sum();
            diag_strides.push(s);
        }
    }
    // SAFETY: every index in `out_shape` stays within bounds of `v` along each repeated group.
    let diag_view = unsafe { View::from_raw_parts(v.ptr, &out_shape, &diag_strides)? };
    Ok((diag_view.to_array(), unique_labels))
}

/// Contracts two operands keeping only indices in `keep`.
fn contract_pair<T: Reduce>(
    (a, la): (Array<T>, Vec<usize>),
    (b, lb): (Array<T>, Vec<usize>),
    keep: &BTreeSet<usize>,
) -> Result<(Array<T>, Vec<usize>)> {
    let mut keep_a = keep.clone();
    keep_a.extend(lb.iter().copied());
    let mut keep_b = keep.clone();
    keep_b.extend(la.iter().copied());
    let (a, la) = sum_unused(a, &la, &keep_a)?;
    let (b, lb) = sum_unused(b, &lb, &keep_b)?;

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

    let pa = a.view().permute(&perm_a)?.to_array();
    let pb = b.view().permute(&perm_b)?.to_array();

    let dim_of = |lbls: &[usize], arr: &Array<T>, set: &[usize]| -> usize {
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
        return Ok((Array::zeros(&out_shape)?, out_lbls));
    }

    let sa = [(m * k) as isize, k as isize, 1];
    let sb = [(k * n) as isize, n as isize, 1];
    let so = [(m * n) as isize, n as isize, 1];
    // SAFETY: contiguous buffers of shapes `[batch_sz, m, k]` and `[batch_sz, k, n]`.
    let out_flat = unsafe {
        Array::build(&[batch_sz, m, n], |out, _| {
            matmul_raw(
                &[batch_sz],
                [m, k, n],
                (pa.as_slice().as_ptr(), &sa),
                (pb.as_slice().as_ptr(), &sb),
                (out, &so),
            );
        })
    };
    Ok((out_flat.reshape(&out_shape)?, out_lbls))
}

fn sum_unused<T: Reduce>(
    arr: Array<T>,
    labels: &[usize],
    keep: &BTreeSet<usize>,
) -> Result<(Array<T>, Vec<usize>)> {
    let mut kept_axes = Vec::new();
    let mut kept_lbls = Vec::new();
    let mut dropped_axes = Vec::new();
    for (i, &lbl) in labels.iter().enumerate() {
        if keep.contains(&lbl) {
            kept_axes.push(i);
            kept_lbls.push(lbl);
        } else {
            dropped_axes.push(i);
        }
    }
    if dropped_axes.is_empty() {
        return Ok((arr, kept_lbls));
    }
    let out_shape: Vec<usize> = kept_axes.iter().map(|&i| arr.shape()[i]).collect();
    let red_count: usize = dropped_axes.iter().map(|&i| arr.shape()[i]).product();
    if red_count == 0 || out_shape.contains(&0) {
        return Ok((Array::zeros(&out_shape)?, kept_lbls));
    }
    let mut perm = kept_axes;
    perm.extend(dropped_axes);
    let ordered = arr.view().permute(&perm)?.to_array();
    let mut full_shape = out_shape.clone();
    full_shape.push(red_count);
    let reshaped = ordered.reshape(&full_shape)?;
    let mut out = Array::zeros(&out_shape)?;
    let mut out_strides = c_strides(&out_shape);
    out_strides.push(0);
    let zeros = vec![0isize; full_shape.len()];
    let full_strides = c_strides(&full_shape);
    // SAFETY: `reshaped` is valid and `out` is distinct fresh memory.
    unsafe {
        let a_tup = (reshaped.as_slice().as_ptr(), full_strides.as_slice());
        let b_tup = (&() as *const (), zeros.as_slice());
        let o_tup = (out.as_mut_slice().as_mut_ptr(), out_strides.as_slice());
        if T::FLOAT {
            fold::<8, T, (), T>(
                &full_shape,
                a_tup,
                b_tup,
                o_tup,
                |x, _| x,
                T::add,
                usize::MAX,
                usize::MAX,
            );
        } else {
            fold::<1, T, (), T>(
                &full_shape,
                a_tup,
                b_tup,
                o_tup,
                |x, _| x,
                T::add,
                usize::MAX,
                usize::MAX,
            );
        }
    }
    Ok((out, kept_lbls))
}

fn finalize_output<T: Reduce>(
    arr: Array<T>,
    labels: &[usize],
    output: &[usize],
    dim_sizes: &[usize],
) -> Result<Array<T>> {
    let keep: BTreeSet<usize> = output.iter().copied().collect();
    let (arr, labels) = sum_unused(arr, labels, &keep)?;
    if labels == output {
        return Ok(arr);
    }
    let mut perm = Vec::with_capacity(output.len());
    for &lbl in output {
        let pos = labels
            .iter()
            .position(|&x| x == lbl)
            .ok_or(Error::ShapeMismatch)?;
        perm.push(pos);
    }
    let out = arr.view().permute(&perm)?.to_array();
    let expected: Vec<usize> = output.iter().map(|&l| dim_sizes[l]).collect();
    if out.shape() != expected.as_slice() {
        return out.broadcast_to_array(&expected);
    }
    Ok(out)
}

trait BroadcastExt<T: Copy> {
    fn broadcast_to_array(&self, shape: &[usize]) -> Result<Array<T>>;
}
impl<T: Copy> BroadcastExt<T> for Array<T> {
    fn broadcast_to_array(&self, shape: &[usize]) -> Result<Array<T>> {
        Ok(self.view().broadcast_to(shape)?.to_array())
    }
}
