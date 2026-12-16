//! Products of vectors and matrices.

use crate::kernels::reduce::fold;
use crate::kernels::typed::{Array, AsView, View};
use crate::kernels::walk::{broadcast_shape, walk};
use crate::{Error, MAX_NDIM, Number, Reduce, Result};

/// Up to as many multiplications, the simplest loop is the fastest.
const TINY: usize = 5 * 5 * 5;
/// Multiplications from which packing the matrices pays off.
const GEMM_FROM: usize = 6 * 6 * 6;

/// `out[.., i, j] = sum of a[.., i, k] * b[.., k, j]` for matrices of `m x k` and `k x n`.
///
/// Every array has strides, in elements, for the axes of `stack` and then for rows and columns.
///
/// # Safety
/// As for [`crate::kernels::binary`]: `a` and `b` valid for reads, `out` for writes without overlap.
pub unsafe fn matmul_raw<T: Reduce>(
    stack: &[usize],
    [m, k, n]: [usize; 3],
    a: (*const T, &[isize]),
    b: (*const T, &[isize]),
    out: (*mut T, &[isize]),
) {
    let split = |s: &[isize]| [s[stack.len()], s[stack.len() + 1]];
    let (sa, sb, so) = (split(a.1), split(b.1), split(out.1));
    let outer = [out.1, a.1, b.1].map(|s| &s[..stack.len()]);
    walk(stack, outer, |at, len, step| unsafe {
        for i in 0..len as isize {
            product(
                [m, k, n],
                (a.0.offset(at[1] + i * step[1]), sa),
                (b.0.offset(at[2] + i * step[2]), sb),
                (out.0.offset(at[0] + i * step[0]), so),
            );
        }
    });
}

unsafe fn product<T: Reduce>(
    [m, k, n]: [usize; 3],
    (a, sa): (*const T, [isize; 2]),
    (b, sb): (*const T, [isize; 2]),
    (out, so): (*mut T, [isize; 2]),
) {
    unsafe {
        match T::GEMM {
            Some(gemm) if m.min(k).min(n) > 1 && m * k * n >= GEMM_FROM => {
                return gemm([m, k, n], (a, sa), (b, sb), (out, so));
            }
            _ => {}
        }
        // Tiny matrices: no preparations at all.
        let tiny = m * k * n <= TINY;
        for i in 0..m as isize {
            for j in 0..n as isize {
                let mut sum = T::default();
                for l in 0..if tiny { k as isize } else { 0 } {
                    let x = *a.offset(i * sa[0] + l * sa[1]);
                    sum = sum.add(x.multiply(*b.offset(l * sb[0] + j * sb[1])));
                }
                out.offset(i * so[0] + j * so[1]).write(sum);
            }
        }
        if tiny {
            return;
        }
        let shape = [m, k, n];
        let a = (a, &[sa[0], sa[1], 0][..]);
        let b = (b, &[0, sb[0], sb[1]][..]);
        let out = (out, &[so[0], 0, so[1]][..]);
        if T::FLOAT {
            fold::<16, T, T, T>(
                shape.as_slice(),
                a,
                b,
                out,
                T::multiply,
                T::add,
                usize::MAX,
                usize::MAX,
            )
        } else {
            fold::<1, T, T, T>(
                shape.as_slice(),
                a,
                b,
                out,
                T::multiply,
                T::add,
                usize::MAX,
                usize::MAX,
            )
        }
    }
}

/// `out = a x b` for every pair of 3 elements. Strides are those of `stack` and then of the 3.
///
/// # Safety
/// As for [`matmul_raw`].
pub unsafe fn cross_raw<T: Number>(
    stack: &[usize],
    a: (*const T, &[isize]),
    b: (*const T, &[isize]),
    out: (*mut T, &[isize]),
) {
    let n = stack.len();
    let outer = [out.1, a.1, b.1].map(|s| &s[..n]);
    walk(stack, outer, |at, len, step| unsafe {
        for i in 0..len as isize {
            let a = |j| *a.0.offset(at[1] + i * step[1] + j * a.1[n]);
            let b = |j| *b.0.offset(at[2] + i * step[2] + j * b.1[n]);
            for (j, k, l) in [(0, 1, 2), (1, 2, 0), (2, 0, 1)] {
                let x = a(k).multiply(b(l)).subtract(a(l).multiply(b(k)));
                out.0.offset(at[0] + i * step[0] + j * out.1[n]).write(x);
            }
        }
    });
}

/// The matrix product, `a @ b` in Python. Axes before the last two are stacks of matrices and
/// broadcast; a vector is a row on the left and a column on the right.
///
/// ```
/// # use numers::{Array, matmul};
/// let a = Array::from_vec(vec![1, 2, 3, 4], &[2, 2])?;
/// let v = Array::from_vec(vec![10, 1], &[2])?;
/// assert_eq!(matmul(&a, &a)?.as_slice(), &[7, 10, 15, 22]);
/// assert_eq!(matmul(&a, &v)?.as_slice(), &[12, 34]);
/// # Ok::<(), numers::Error>(())
/// ```
pub fn matmul<T: Reduce>(a: &impl AsView<T>, b: &impl AsView<T>) -> Result<Array<T>> {
    let (a, b) = (a.as_view(), b.as_view());
    let (row, column) = (a.shape().len() == 1, b.shape().len() == 1);
    let a = if row { a.with_axis(0)? } else { a };
    let b = if column { b.with_axis(1)? } else { b };
    let (Some((stack_a, &[m, k])), Some((stack_b, &[l, n]))) =
        (a.shape().split_last_chunk(), b.shape().split_last_chunk())
    else {
        return Err(Error::ShapeMismatch); // a single number
    };
    if k != l {
        return Err(Error::ShapeMismatch);
    }
    let (stack, ndim) = broadcast_shape(stack_a, stack_b)?;
    let mut shape = stack[..ndim].to_vec();
    let a = a.broadcast_to(&[&shape[..], &[m, k]].concat())?;
    let b = b.broadcast_to(&[&shape[..], &[l, n]].concat())?;
    shape.extend([m, n]);
    if shape.len() > MAX_NDIM {
        return Err(Error::TooManyDims(shape.len()));
    }
    // SAFETY: both are valid views whose shapes fit, the output is fresh memory.
    let out = unsafe {
        Array::build(&shape, |out, s| {
            let a = (a.ptr, a.layout.strides());
            let b = (b.ptr, b.layout.strides());
            matmul_raw(&shape[..ndim], [m, k, n], a, b, (out, s))
        })
    };
    if row {
        shape.remove(ndim);
    }
    if column {
        shape.pop();
    }
    out.reshape(&shape)
}

/// The sum of the products of the elements of two arrays with the same shape.
///
/// ```
/// # use numers::{Array, vdot};
/// let a = Array::from_vec(vec![1.0, 2.0, 3.0], &[3])?;
/// assert_eq!(vdot(&a, &a)?, 14.0);
/// # Ok::<(), numers::Error>(())
/// ```
pub fn vdot<T: Reduce>(a: &impl AsView<T>, b: &impl AsView<T>) -> Result<T> {
    let (a, b) = (a.as_view(), b.as_view());
    if a.shape() != b.shape() {
        return Err(Error::ShapeMismatch);
    }
    let mut out = T::default();
    let zeros = [0; MAX_NDIM];
    // SAFETY: both are valid views with this shape, the result is one element.
    unsafe {
        let (shape, o) = (a.shape(), (&raw mut out, &zeros[..a.shape().len()]));
        let (a, b) = ((a.ptr, a.layout.strides()), (b.ptr, b.layout.strides()));
        fold::<16, T, T, T>(shape, a, b, o, T::multiply, T::add, usize::MAX, usize::MAX);
    }
    Ok(out)
}

/// Every element of `a` times every element of `b`, a matrix with a row for each element of `a`.
///
/// ```
/// # use numers::{Array, outer};
/// let (a, b) = (Array::arange(1, 3, 1)?, Array::arange(1, 4, 1)?);
/// assert_eq!(outer(&a, &b)?.as_slice(), &[1, 2, 3, 2, 4, 6]);
/// # Ok::<(), numers::Error>(())
/// ```
pub fn outer<T: Reduce>(a: &impl AsView<T>, b: &impl AsView<T>) -> Result<Array<T>> {
    let column = |x: View<T>| {
        let data = x.to_array().into_vec();
        let n = data.len();
        Array::from_vec(data, &[n, 1])
    };
    let (a, b) = (column(a.as_view())?, column(b.as_view())?);
    crate::kernels::ops::multiply(&a, &b.view().t())
}

/// The cross product of vectors with 3 elements along the last axis. The other axes broadcast.
///
/// ```
/// # use numers::{Array, cross};
/// let x = Array::from_vec(vec![1, 0, 0], &[3])?;
/// let y = Array::from_vec(vec![0, 1, 0], &[3])?;
/// assert_eq!(cross(&x, &y)?.as_slice(), &[0, 0, 1]);
/// # Ok::<(), numers::Error>(())
/// ```
pub fn cross<T: Number>(a: &impl AsView<T>, b: &impl AsView<T>) -> Result<Array<T>> {
    let (a, b) = (a.as_view(), b.as_view());
    if a.shape().last() != Some(&3) || b.shape().last() != Some(&3) {
        return Err(Error::ShapeMismatch);
    }
    let (shape, ndim) = broadcast_shape(a.shape(), b.shape())?;
    let shape = &shape[..ndim];
    let (a, b) = (a.broadcast_to(shape)?, b.broadcast_to(shape)?);
    // SAFETY: both are valid views with this shape, the output is fresh memory.
    Ok(unsafe {
        Array::build(shape, |out, s| {
            let a = (a.ptr, a.layout.strides());
            let b = (b.ptr, b.layout.strides());
            cross_raw(&shape[..ndim - 1], a, b, (out, s))
        })
    })
}
