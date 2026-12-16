//! Extra array functions: differences, calculus, convolution, interpolation, statistics,
//! histograms, lexicographical sorting, set operations, and Array API unique variants.

use crate::kernels::element::{Cast, RawBool};
use crate::kernels::index::row;
use crate::kernels::linalg::matmul;
use crate::kernels::sort::{Side, Unique, distinct, distinct_all, distinct_counts, rows, search};
use crate::kernels::typed::{Array, AsView, View};
use crate::kernels::walk::unary;
use crate::{Element, Error, Float, Number, Reduce, Result};

/// Mode for [`convolve`] and [`correlate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConvolveMode {
    /// Output of length `n + m - 1` (every point of overlap).
    Full,
    /// Output of length `max(n, m)` (centered).
    Same,
    /// Output of length `max(n, m) - min(n, m) + 1` (full overlap only).
    Valid,
}

/// Spacing specification along one axis for [`gradient`].
#[derive(Clone, Copy, Debug)]
pub enum GradientSpacing<'a, T> {
    /// Uniform spacing between adjacent points.
    Uniform(T),
    /// Coordinate values along the axis, matching the axis length.
    Coords(&'a [T]),
}

/// Bin specification for [`histogram_bin_edges`], [`histogram2d`], and [`histogramdd`].
#[derive(Clone, Copy, Debug)]
pub enum HistBins<'a, T> {
    /// Fixed number of equal-width bins.
    Count(usize),
    /// Automatic estimator (`min(max(fd, sqrt/2), sturges)`).
    Auto,
    /// Freedman-Diaconis estimator.
    Fd,
    /// Doane's estimator.
    Doane,
    /// Scott's normal reference rule.
    Scott,
    /// Stone's cross-validation ISE estimator.
    Stone,
    /// Rice rule.
    Rice,
    /// Sturges' formula.
    Sturges,
    /// Square-root rule.
    Sqrt,
    /// Explicit monotonically non-decreasing bin edges.
    Edges(&'a [T]),
}

// ---------------------------------------------------------------------------
// diff & ediff1d
// ---------------------------------------------------------------------------

/// Computes the `n`-th discrete difference along `axis` for every row.
///
/// # Safety
/// `a` must be valid for reads of `shape`, and `out` must be valid for writes of `shape` with
/// axis `axis` shortened by `n` (or length `0` when `shape[axis] <= n`).
pub unsafe fn diff_rows<T: Copy>(
    shape: &[usize],
    axis: usize,
    n: usize,
    a: (*const T, &[isize]),
    out: (*mut T, &[isize]),
    sub: impl Fn(T, T) -> T + Sync,
) {
    if n == 0 {
        unsafe { unary(shape, a, out, |x| x) };
        return;
    }
    let len = shape[axis];
    if len <= n {
        return;
    }
    let (sa, so) = (a.1[axis], out.1[axis]);
    if n == 1 {
        let count = (len - 1) as isize;
        unsafe {
            rows(shape, axis, a, out, |ap, op| {
                for i in 0..count {
                    op.offset(i * so)
                        .write(sub(*ap.offset((i + 1) * sa), *ap.offset(i * sa)));
                }
            });
        }
        return;
    }
    let mut buf = Vec::with_capacity(len);
    unsafe {
        rows(shape, axis, a, out, |ap, op| {
            buf.clear();
            for i in 0..len as isize {
                buf.push(*ap.offset(i * sa));
            }
            for _ in 0..n {
                for i in 0..buf.len() - 1 {
                    buf[i] = sub(buf[i + 1], buf[i]);
                }
                buf.pop();
            }
            for (i, &val) in buf.iter().enumerate() {
                op.offset(i as isize * so).write(val);
            }
        });
    }
}

/// The `n`-th discrete difference along `axis`.
pub fn diff<T: Number>(a: &impl AsView<T>, n: usize, axis: usize) -> Result<Array<T>> {
    let v = a.as_view();
    v.check_axis(axis)?;
    if n == 0 {
        return Ok(v.to_array());
    }
    let mut out_shape = v.shape().to_vec();
    out_shape[axis] = out_shape[axis].saturating_sub(n);
    let ap = (v.ptr, v.layout.strides());
    // SAFETY: `diff_rows` initializes all elements of `out_shape`.
    Ok(unsafe {
        Array::build(&out_shape, |out, so| {
            diff_rows(v.shape(), axis, n, ap, (out, so), T::subtract);
        })
    })
}

/// Writes flattened consecutive differences with optional `to_begin` and `to_end` slices into `out`.
///
/// # Safety
/// `a` must be valid for reading `n` elements strided by `a.1`. `out` must be valid for writing
/// `to_begin.len() + n.saturating_sub(1) + to_end.len()` elements.
pub unsafe fn ediff1d_raw<T: Number>(
    n: usize,
    a: (*const T, isize),
    to_begin: &[T],
    to_end: &[T],
    out: *mut T,
) {
    unsafe {
        let b_len = to_begin.len();
        if b_len > 0 {
            out.copy_from_nonoverlapping(to_begin.as_ptr(), b_len);
        }
        let d_len = n.saturating_sub(1);
        for i in 0..d_len {
            let x0 = *a.0.offset(i as isize * a.1);
            let x1 = *a.0.offset((i as isize + 1) * a.1);
            out.add(b_len + i).write(x1.subtract(x0));
        }
        if !to_end.is_empty() {
            out.add(b_len + d_len)
                .copy_from_nonoverlapping(to_end.as_ptr(), to_end.len());
        }
    }
}

/// The differences between consecutive elements of the flattened array, optionally with
/// `to_begin` prepended and `to_end` appended.
pub fn ediff1d<T: Number>(
    a: &impl AsView<T>,
    to_end: Option<&[T]>,
    to_begin: Option<&[T]>,
) -> Array<T> {
    let flat = a.as_view().to_array();
    let s = flat.as_slice();
    let tb = to_begin.unwrap_or(&[]);
    let te = to_end.unwrap_or(&[]);
    let total = tb.len() + s.len().saturating_sub(1) + te.len();
    // SAFETY: `ediff1d_raw` writes all `total` elements.
    unsafe {
        Array::build(&[total], |out, _| {
            ediff1d_raw(s.len(), (s.as_ptr(), 1), tb, te, out);
        })
    }
}

// ---------------------------------------------------------------------------
// gradient
// ---------------------------------------------------------------------------

/// Precomputed finite-difference coefficients along one axis of length `n`.
enum GradPlan<T: Float> {
    Uniform {
        n: usize,
        dx: T,
        edge_order: usize,
    },
    NonUniform {
        n: usize,
        dx: Vec<T>,
        a_int: Vec<T>,
        b_int: Vec<T>,
        c_int: Vec<T>,
        edge_order: usize,
        left_abc: [T; 3],
        right_abc: [T; 3],
    },
}

impl<T: Float> GradPlan<T> {
    fn new(n: usize, spacing: GradientSpacing<'_, T>, edge_order: usize) -> Result<Self> {
        if !(edge_order == 1 || edge_order == 2) {
            return Err(Error::ZeroStep);
        }
        if n <= edge_order {
            return Err(Error::Empty);
        }
        match spacing {
            GradientSpacing::Uniform(dx) => Ok(Self::Uniform { n, dx, edge_order }),
            GradientSpacing::Coords(coords) => {
                if coords.len() != n {
                    return Err(Error::ShapeMismatch);
                }
                let mut dx: Vec<T> = coords.windows(2).map(|w| w[1].subtract(w[0])).collect();
                if dx.iter().all(|&d| d == dx[0]) {
                    return Ok(Self::Uniform {
                        n,
                        dx: dx[0],
                        edge_order,
                    });
                }
                let mut a_int = Vec::with_capacity(n.saturating_sub(2));
                let mut b_int = Vec::with_capacity(n.saturating_sub(2));
                let mut c_int = Vec::with_capacity(n.saturating_sub(2));
                for i in 0..n.saturating_sub(2) {
                    let (dx1, dx2) = (dx[i], dx[i + 1]);
                    let sum = dx1.add(dx2);
                    let prod = dx1.multiply(dx2);
                    a_int.push(dx2.negative().divide(dx1.multiply(sum)));
                    b_int.push(dx2.subtract(dx1).divide(prod));
                    c_int.push(dx1.divide(dx2.multiply(sum)));
                }
                let two = T::from_f64(2.0);
                let (left_abc, right_abc) = if edge_order == 2 {
                    let (dx1, dx2) = (dx[0], dx[1]);
                    let sum = dx1.add(dx2);
                    let left = [
                        two.multiply(dx1)
                            .add(dx2)
                            .negative()
                            .divide(dx1.multiply(sum)),
                        sum.divide(dx1.multiply(dx2)),
                        dx1.negative().divide(dx2.multiply(sum)),
                    ];
                    let (rx1, rx2) = (dx[n - 3], dx[n - 2]);
                    let rsum = rx1.add(rx2);
                    let right = [
                        rx2.divide(rx1.multiply(rsum)),
                        rsum.negative().divide(rx1.multiply(rx2)),
                        two.multiply(rx2).add(rx1).divide(rx2.multiply(rsum)),
                    ];
                    (left, right)
                } else {
                    let z = T::default();
                    ([z, z, z], [z, z, z])
                };
                // Keep dx only for edge_order == 1 endpoints.
                if edge_order == 2 {
                    dx.clear();
                }
                Ok(Self::NonUniform {
                    n,
                    dx,
                    a_int,
                    b_int,
                    c_int,
                    edge_order,
                    left_abc,
                    right_abc,
                })
            }
        }
    }

    unsafe fn apply_row(&self, ap: *const T, sa: isize, op: *mut T, so: isize) {
        let two = T::from_f64(2.0);
        unsafe {
            match self {
                Self::Uniform { n, dx, edge_order } => {
                    let n = *n as isize;
                    let two_dx = two.multiply(*dx);
                    for i in 1..n - 1 {
                        let diff = (*ap.offset((i + 1) * sa)).subtract(*ap.offset((i - 1) * sa));
                        op.offset(i * so).write(diff.divide(two_dx));
                    }
                    if *edge_order == 1 {
                        op.write((*ap.offset(sa)).subtract(*ap).divide(*dx));
                        op.offset((n - 1) * so).write(
                            (*ap.offset((n - 1) * sa))
                                .subtract(*ap.offset((n - 2) * sa))
                                .divide(*dx),
                        );
                    } else {
                        let a0 = T::from_f64(-1.5).divide(*dx);
                        let b0 = two.divide(*dx);
                        let c0 = T::from_f64(-0.5).divide(*dx);
                        op.write(
                            a0.multiply(*ap)
                                .add(b0.multiply(*ap.offset(sa)))
                                .add(c0.multiply(*ap.offset(2 * sa))),
                        );
                        let an = T::from_f64(0.5).divide(*dx);
                        let bn = T::from_f64(-2.0).divide(*dx);
                        let cn = T::from_f64(1.5).divide(*dx);
                        op.offset((n - 1) * so).write(
                            an.multiply(*ap.offset((n - 3) * sa))
                                .add(bn.multiply(*ap.offset((n - 2) * sa)))
                                .add(cn.multiply(*ap.offset((n - 1) * sa))),
                        );
                    }
                }
                Self::NonUniform {
                    n,
                    dx,
                    a_int,
                    b_int,
                    c_int,
                    edge_order,
                    left_abc,
                    right_abc,
                } => {
                    let n = *n as isize;
                    for i in 1..n - 1 {
                        let k = (i - 1) as usize;
                        let val = a_int[k]
                            .multiply(*ap.offset((i - 1) * sa))
                            .add(b_int[k].multiply(*ap.offset(i * sa)))
                            .add(c_int[k].multiply(*ap.offset((i + 1) * sa)));
                        op.offset(i * so).write(val);
                    }
                    if *edge_order == 1 {
                        op.write((*ap.offset(sa)).subtract(*ap).divide(dx[0]));
                        op.offset((n - 1) * so).write(
                            (*ap.offset((n - 1) * sa))
                                .subtract(*ap.offset((n - 2) * sa))
                                .divide(dx[(n - 2) as usize]),
                        );
                    } else {
                        op.write(
                            left_abc[0]
                                .multiply(*ap)
                                .add(left_abc[1].multiply(*ap.offset(sa)))
                                .add(left_abc[2].multiply(*ap.offset(2 * sa))),
                        );
                        op.offset((n - 1) * so).write(
                            right_abc[0]
                                .multiply(*ap.offset((n - 3) * sa))
                                .add(right_abc[1].multiply(*ap.offset((n - 2) * sa)))
                                .add(right_abc[2].multiply(*ap.offset((n - 1) * sa))),
                        );
                    }
                }
            }
        }
    }
}

/// Computes the gradient along `axis` for every row.
///
/// # Safety
/// `f` and `out` must be valid for `shape`. `shape[axis]` must exceed `edge_order`.
pub unsafe fn gradient_rows<T: Float>(
    shape: &[usize],
    axis: usize,
    spacing: GradientSpacing<'_, T>,
    edge_order: usize,
    f: (*const T, &[isize]),
    out: (*mut T, &[isize]),
) -> Result<()> {
    let plan = GradPlan::new(shape[axis], spacing, edge_order)?;
    let (sa, so) = (f.1[axis], out.1[axis]);
    unsafe {
        rows(shape, axis, f, out, |ap, op| plan.apply_row(ap, sa, op, so));
    }
    Ok(())
}

/// Numerical gradient along a single `axis`.
pub fn gradient_axis<T: Float>(
    f: &impl AsView<T>,
    spacing: GradientSpacing<'_, T>,
    axis: usize,
    edge_order: usize,
) -> Result<Array<T>> {
    let v = f.as_view();
    v.check_axis(axis)?;
    let plan = GradPlan::new(v.shape()[axis], spacing, edge_order)?;
    let (sa, fp) = (v.layout.strides()[axis], (v.ptr, v.layout.strides()));
    // SAFETY: `GradPlan` validates shape and writes every element.
    Ok(unsafe {
        Array::build(v.shape(), |out, so| {
            rows(v.shape(), axis, fp, (out, so), |ap, op| {
                plan.apply_row(ap, sa, op, so[axis]);
            });
        })
    })
}

/// Numerical gradient along each axis in `axes`.
pub fn gradient<T: Float>(
    f: &impl AsView<T>,
    spacings: &[GradientSpacing<'_, T>],
    axes: &[usize],
    edge_order: usize,
) -> Result<Vec<Array<T>>> {
    if spacings.len() != axes.len() {
        return Err(Error::ShapeMismatch);
    }
    let v = f.as_view();
    axes.iter()
        .zip(spacings)
        .map(|(&axis, &sp)| gradient_axis(&v, sp, axis, edge_order))
        .collect()
}

// ---------------------------------------------------------------------------
// trapezoid
// ---------------------------------------------------------------------------

/// Integrates along `axis` using the composite trapezoidal rule.
///
/// # Safety
/// `y` (and `x`, if present) must be valid for reads of `shape`. `out` must have `shape` with
/// axis `axis` collapsed (stride `0` at `axis` or omitted).
pub unsafe fn trapezoid_rows<T: Float>(
    shape: &[usize],
    axis: usize,
    y: (*const T, &[isize]),
    x: Option<(*const T, &[isize])>,
    dx: T,
    out: (*mut T, &[isize]),
) {
    let n = shape[axis];
    let half = T::from_f64(0.5);
    let sy = y.1[axis];
    if n < 2 {
        unsafe {
            rows(shape, axis, y, out, |_, op| op.write(T::default()));
        }
        return;
    }
    match x {
        None => unsafe {
            rows(shape, axis, y, out, |yp, op| {
                let mut sum = T::default();
                for i in 0..(n - 1) as isize {
                    let y0 = *yp.offset(i * sy);
                    let y1 = *yp.offset((i + 1) * sy);
                    sum = sum.add(dx.multiply(y1.add(y0)).multiply(half));
                }
                op.write(sum);
            });
        },
        Some(x) => {
            let sx = x.1[axis];
            let mut outer = [1; crate::MAX_NDIM];
            outer[..shape.len()].copy_from_slice(shape);
            outer[axis] = 1;
            crate::kernels::walk::walk(
                &outer[..shape.len()],
                [out.1, y.1, x.1],
                |at, len, step| {
                    for j in 0..len as isize {
                        unsafe {
                            let yp = y.0.offset(at[1] + j * step[1]);
                            let xp = x.0.offset(at[2] + j * step[2]);
                            let op = out.0.offset(at[0] + j * step[0]);
                            let mut sum = T::default();
                            for i in 0..(n - 1) as isize {
                                let d = (*xp.offset((i + 1) * sx)).subtract(*xp.offset(i * sx));
                                let y0 = *yp.offset(i * sy);
                                let y1 = *yp.offset((i + 1) * sy);
                                sum = sum.add(d.multiply(y1.add(y0)).multiply(half));
                            }
                            op.write(sum);
                        }
                    }
                },
            );
        }
    }
}

/// Definite integral along `axis` via the composite trapezoidal rule.
pub fn trapezoid<T: Float>(
    y: &impl AsView<T>,
    x: Option<&impl AsView<T>>,
    dx: T,
    axis: usize,
) -> Result<Array<T>> {
    let yv = y.as_view();
    yv.check_axis(axis)?;
    let x_view = x.map(AsView::as_view);
    let mut x_strides_buf = [0isize; crate::MAX_NDIM];
    let x_arg = if let Some(xv) = x_view {
        if xv.shape().len() == 1 {
            if xv.shape()[0] != yv.shape()[axis] {
                return Err(Error::ShapeMismatch);
            }
            x_strides_buf[axis] = xv.layout.strides()[0];
        } else {
            x_strides_buf = crate::kernels::walk::broadcast_strides(
                xv.shape(),
                xv.layout.strides(),
                yv.shape(),
            )?;
        }
        Some((xv.ptr, &x_strides_buf[..yv.shape().len()]))
    } else {
        None
    };

    let mut out_shape: Vec<usize> = yv
        .shape()
        .iter()
        .enumerate()
        .filter(|&(i, _)| i != axis)
        .map(|(_, &s)| s)
        .collect();
    if out_shape.is_empty() {
        out_shape.push(1);
    }
    let mut out = Array::zeros(&out_shape)?;
    let mut out_strides = Vec::with_capacity(yv.shape().len());
    let mut idx = 0;
    let built_strides = out.view().layout.strides().to_vec();
    for i in 0..yv.shape().len() {
        if i == axis {
            out_strides.push(0);
        } else {
            out_strides.push(built_strides[idx]);
            idx += 1;
        }
    }
    let op = (out.as_mut_slice().as_mut_ptr(), out_strides.as_slice());
    let yp = (yv.ptr, yv.layout.strides());
    unsafe { trapezoid_rows(yv.shape(), axis, yp, x_arg, dx, op) };
    if yv.shape().len() == 1 {
        out.reshape(&[])
    } else {
        Ok(out)
    }
}

// ---------------------------------------------------------------------------
// convolve & correlate
// ---------------------------------------------------------------------------

/// Output length for `correlate` / `convolve` of arrays of lengths `n` and `m`.
pub fn correlate_len(n: usize, m: usize, mode: ConvolveMode) -> usize {
    match mode {
        ConvolveMode::Full => n + m - 1,
        ConvolveMode::Same => n.max(m),
        ConvolveMode::Valid => n.max(m) - n.min(m) + 1,
    }
}

/// Computes `correlate(a, v, mode)` into `out`.
///
/// # Safety
/// `a` and `v` must be valid for `n` and `m` elements (`n > 0, m > 0`), and `out` must be valid
/// for [`correlate_len(n, m, mode)`] writes.
pub unsafe fn correlate_raw<T: Element>(
    (ap, n, sa): (*const T, usize, isize),
    (vp, m, sv): (*const T, usize, isize),
    mode: ConvolveMode,
    out: *mut T,
) {
    let full_len = n + m - 1;
    let (start, out_len) = match mode {
        ConvolveMode::Full => (0, full_len),
        ConvolveMode::Same => (if n >= m { (m - 1) / 2 } else { n / 2 }, n.max(m)),
        ConvolveMode::Valid => (n.min(m) - 1, n.max(m) - n.min(m) + 1),
    };
    unsafe {
        for idx in 0..out_len {
            let k = start + idx;
            let i_lo = (k + 1).saturating_sub(m);
            let i_hi = n.min(k + 1);
            let mut acc = T::default();
            for i in i_lo..i_hi {
                let a_val = *ap.offset(i as isize * sa);
                let v_val = *vp.offset((m - 1 + i - k) as isize * sv);
                let prod = a_val.multiply(v_val);
                acc = if i == i_lo { prod } else { acc.add(prod) };
            }
            out.add(idx).write(acc);
        }
    }
}

/// Computes `convolve(a, v, mode)` into `out`.
///
/// # Safety
/// Same as [`correlate_raw`].
pub unsafe fn convolve_raw<T: Element>(
    a: (*const T, usize, isize),
    v: (*const T, usize, isize),
    mode: ConvolveMode,
    out: *mut T,
) {
    let (a, v) = if v.1 > a.1 { (v, a) } else { (a, v) };
    let v_rev = unsafe { (v.0.offset((v.1 as isize - 1) * v.2), v.1, -v.2) };
    unsafe { correlate_raw(a, v_rev, mode, out) };
}

/// Discrete linear convolution of two 1-D arrays.
pub fn convolve<T: Element>(
    a: &impl AsView<T>,
    v: &impl AsView<T>,
    mode: ConvolveMode,
) -> Result<Array<T>> {
    let (av, vv) = (a.as_view(), v.as_view());
    let (&[n], &[m]) = (av.shape(), vv.shape()) else {
        return Err(Error::ShapeMismatch);
    };
    if n == 0 || m == 0 {
        return Err(Error::Empty);
    }
    let len = correlate_len(n, m, mode);
    let a_raw = (av.ptr, n, av.layout.strides()[0]);
    let v_raw = (vv.ptr, m, vv.layout.strides()[0]);
    Ok(unsafe { Array::build(&[len], |out, _| convolve_raw(a_raw, v_raw, mode, out)) })
}

/// Cross-correlation of two 1-D arrays.
pub fn correlate<T: Element>(
    a: &impl AsView<T>,
    v: &impl AsView<T>,
    mode: ConvolveMode,
) -> Result<Array<T>> {
    let (av, vv) = (a.as_view(), v.as_view());
    let (&[n], &[m]) = (av.shape(), vv.shape()) else {
        return Err(Error::ShapeMismatch);
    };
    if n == 0 || m == 0 {
        return Err(Error::Empty);
    }
    let len = correlate_len(n, m, mode);
    let a_raw = (av.ptr, n, av.layout.strides()[0]);
    let v_raw = (vv.ptr, m, vv.layout.strides()[0]);
    Ok(unsafe { Array::build(&[len], |out, _| correlate_raw(a_raw, v_raw, mode, out)) })
}

// ---------------------------------------------------------------------------
// interp
// ---------------------------------------------------------------------------

#[inline(always)]
fn interp_point(xv: f64, xp: &[f64], fp: &[f64], left: f64, right: f64) -> f64 {
    let n = xp.len();
    if xv.is_nan() {
        return f64::NAN;
    }
    if xv < xp[0] {
        return left;
    }
    if xv > xp[n - 1] {
        return right;
    }
    if xv == xp[n - 1] {
        return fp[n - 1];
    }
    // Binary search for largest j where xp[j] <= xv.
    let mut lo = 0;
    let mut hi = n;
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if xp[mid] <= xv {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    if xv == xp[lo] {
        return fp[lo];
    }
    let x0 = xp[lo];
    let x1 = xp[lo + 1];
    let y0 = fp[lo];
    let y1 = fp[lo + 1];
    if y0 == y1 {
        return y0;
    }
    let slope = (y1 - y0) / (x1 - x0);
    let res = y0 + (xv - x0) * slope;
    if res.is_nan() {
        y1 + (xv - x1) * slope
    } else {
        res
    }
}

/// Evaluates piecewise linear interpolant `(xp, fp)` at every element of `x`.
///
/// # Safety
/// `xp` and `fp` must be non-empty of equal length, and `x` and `out` valid for `shape`.
pub unsafe fn interp_raw(
    xp: &[f64],
    fp: &[f64],
    left: f64,
    right: f64,
    shape: &[usize],
    x: (*const f64, &[isize]),
    out: (*mut f64, &[isize]),
) {
    unsafe {
        unary(shape, x, out, |xv| interp_point(xv, xp, fp, left, right));
    }
}

/// Prepares periodic `(xp, fp)` by normalizing mod `period`, sorting, and wrapping endpoints.
pub fn prepare_periodic_interp(
    xp: &[f64],
    fp: &[f64],
    period: f64,
) -> Result<(Vec<f64>, Vec<f64>)> {
    if period == 0.0 || !period.is_finite() {
        return Err(Error::ZeroStep);
    }
    if xp.is_empty() || xp.len() != fp.len() {
        return Err(Error::ShapeMismatch);
    }
    let p = period.abs();
    let mut idx: Vec<usize> = (0..xp.len()).collect();
    let xp_mod: Vec<f64> = xp.iter().map(|&v| v.rem_euclid(p)).collect();
    idx.sort_by(|&a, &b| xp_mod[a].total_cmp(&xp_mod[b]));
    let mut x_out = Vec::with_capacity(xp.len() + 2);
    let mut f_out = Vec::with_capacity(fp.len() + 2);
    let last = *idx.last().unwrap();
    let first = idx[0];
    x_out.push(xp_mod[last] - p);
    f_out.push(fp[last]);
    for &i in &idx {
        x_out.push(xp_mod[i]);
        f_out.push(fp[i]);
    }
    x_out.push(xp_mod[first] + p);
    f_out.push(fp[first]);
    Ok((x_out, f_out))
}

/// One-dimensional piecewise linear interpolation.
pub fn interp(
    x: &impl AsView<f64>,
    xp: &[f64],
    fp: &[f64],
    left: Option<f64>,
    right: Option<f64>,
    period: Option<f64>,
) -> Result<Array<f64>> {
    if xp.is_empty() || xp.len() != fp.len() {
        return Err(Error::ShapeMismatch);
    }
    let xv = x.as_view();
    if let Some(p) = period {
        let (xp_p, fp_p) = prepare_periodic_interp(xp, fp, p)?;
        let p_abs = p.abs();
        let (l, r) = (fp_p[0], *fp_p.last().unwrap());
        return Ok(unsafe {
            Array::build(xv.shape(), |out, so| {
                unary(xv.shape(), (xv.ptr, xv.layout.strides()), (out, so), |v| {
                    interp_point(v.rem_euclid(p_abs), &xp_p, &fp_p, l, r)
                });
            })
        });
    }
    let (l, r) = (left.unwrap_or(fp[0]), right.unwrap_or(*fp.last().unwrap()));
    Ok(unsafe {
        Array::build(xv.shape(), |out, so| {
            interp_raw(
                xp,
                fp,
                l,
                r,
                xv.shape(),
                (xv.ptr, xv.layout.strides()),
                (out, so),
            );
        })
    })
}

// ---------------------------------------------------------------------------
// cov & corrcoef
// ---------------------------------------------------------------------------

/// Normalizes `cov` parameters and computes the covariance matrix `(R, R)` (or `(0, 0)`).
/// Returns `(matrix, squeeze_to_0d)` or `Err(Error::Empty)` when `fact <= 0` (so Python can fall
/// back to NumPy for exact warnings).
pub fn cov_matrix<T: Float + Reduce>(
    m: &impl AsView<T>,
    y: Option<&impl AsView<T>>,
    rowvar: bool,
    ddof: isize,
    fweights: Option<&[T]>,
    aweights: Option<&[T]>,
) -> Result<(Array<T>, bool)> {
    let mv = m.as_view();
    if mv.shape().len() > 2 {
        return Err(Error::TooManyDims(mv.shape().len()));
    }
    let m_arr = mv.to_array();
    let m_ndim = mv.shape().len();
    let (m_rows, m_cols) = match *mv.shape() {
        [] => (1, 1),
        [n] => (1, n),
        [r, c] => (r, c),
        _ => unreachable!(),
    };
    let mut rows_data: Vec<T> = Vec::new();
    let (mut n_vars, n_obs) = if !rowvar && m_ndim != 1 {
        (m_cols, m_rows)
    } else {
        (m_rows, m_cols)
    };
    if !rowvar && m_ndim != 1 {
        rows_data.reserve(m_rows * m_cols);
        for c in 0..m_cols {
            for r in 0..m_rows {
                rows_data.push(m_arr.as_slice()[r * m_cols + c]);
            }
        }
    } else {
        rows_data.extend_from_slice(m_arr.as_slice());
    }
    if n_vars == 0 {
        return Ok((Array::zeros(&[0, 0])?, false));
    }
    if let Some(y_view) = y {
        let yv = y_view.as_view();
        if yv.shape().len() > 2 {
            return Err(Error::TooManyDims(yv.shape().len()));
        }
        let y_arr = yv.to_array();
        let (yr, yc) = match *yv.shape() {
            [] => (1, 1),
            [n] => (1, n),
            [r, c] => (r, c),
            _ => unreachable!(),
        };
        let transpose_y = !rowvar && yr != 1;
        let (y_vars, y_obs) = if transpose_y { (yc, yr) } else { (yr, yc) };
        if y_obs != n_obs {
            return Err(Error::ShapeMismatch);
        }
        n_vars += y_vars;
        if transpose_y {
            rows_data.reserve(yr * yc);
            for c in 0..yc {
                for r in 0..yr {
                    rows_data.push(y_arr.as_slice()[r * yc + c]);
                }
            }
        } else {
            rows_data.extend_from_slice(y_arr.as_slice());
        }
    }

    if let Some(fw) = fweights
        && (fw.len() != n_obs || fw.iter().any(|&v| v < T::default() || v != v.rint()))
    {
        return Err(Error::ShapeMismatch);
    }
    if let Some(aw) = aweights
        && (aw.len() != n_obs || aw.iter().any(|&v| v < T::default()))
    {
        return Err(Error::ShapeMismatch);
    }

    let w: Option<Vec<T>> = match (fweights, aweights) {
        (None, None) => None,
        (Some(fw), None) => Some(fw.to_vec()),
        (None, Some(aw)) => Some(aw.to_vec()),
        (Some(fw), Some(aw)) => Some(
            fw.iter()
                .zip(aw.iter())
                .map(|(&f, &a)| f.multiply(a))
                .collect(),
        ),
    };

    let w_sum = match &w {
        None => T::from_f64(n_obs as f64),
        Some(wv) => wv.iter().copied().fold(T::default(), T::add),
    };
    if w_sum == T::default() {
        return Err(Error::Empty);
    }
    let ddof_t = T::from_f64(ddof as f64);
    let fact = match (&w, aweights) {
        (None, _) => T::from_f64(n_obs as f64 - ddof as f64),
        (Some(_), None) if ddof == 0 => w_sum,
        (Some(_), None) => w_sum.subtract(ddof_t),
        (Some(_), Some(_)) if ddof == 0 => w_sum,
        (Some(wv), Some(aw)) => {
            let wa_sum = wv
                .iter()
                .zip(aw.iter())
                .map(|(&wi, &ai)| wi.multiply(ai))
                .fold(T::default(), T::add);
            w_sum.subtract(ddof_t.multiply(wa_sum).divide(w_sum))
        }
    };
    if fact <= T::default() || fact.isnan() {
        return Err(Error::Empty);
    }

    // Center each variable row using weighted mean.
    for r in 0..n_vars {
        let row_slice = &mut rows_data[r * n_obs..(r + 1) * n_obs];
        let sum = match &w {
            None => row_slice.iter().copied().fold(T::default(), T::add),
            Some(wv) => row_slice
                .iter()
                .zip(wv.iter())
                .map(|(&x, &wi)| x.multiply(wi))
                .fold(T::default(), T::add),
        };
        let avg = sum.divide(w_sum);
        for x in row_slice.iter_mut() {
            *x = x.subtract(avg);
        }
    }

    let x_mat = Array::from_vec(rows_data, &[n_vars, n_obs])?;
    let mut xt_data = Vec::with_capacity(n_obs * n_vars);
    for c in 0..n_obs {
        let wc = w.as_ref().map_or(T::from_f64(1.0), |wv| wv[c]);
        for r in 0..n_vars {
            xt_data.push(x_mat.as_slice()[r * n_obs + c].multiply(wc));
        }
    }
    let xt_mat = Array::from_vec(xt_data, &[n_obs, n_vars])?;
    let mut cov_mat = matmul(&x_mat, &xt_mat)?;
    let inv_fact = T::from_f64(1.0).divide(fact);
    for v in cov_mat.as_mut_slice() {
        *v = v.multiply(inv_fact);
    }
    Ok((cov_mat, n_vars == 1))
}

/// Sample covariance matrix (squeezed to 0-D if a single variable).
pub fn cov<T: Float + Reduce>(
    m: &impl AsView<T>,
    y: Option<&impl AsView<T>>,
    rowvar: bool,
    ddof: isize,
    fweights: Option<&[T]>,
    aweights: Option<&[T]>,
) -> Result<Array<T>> {
    let (mat, squeeze) = cov_matrix(m, y, rowvar, ddof, fweights, aweights)?;
    if squeeze { mat.reshape(&[]) } else { Ok(mat) }
}

/// Pearson product-moment correlation coefficients.
pub fn corrcoef<T: Float + Reduce>(
    x: &impl AsView<T>,
    y: Option<&impl AsView<T>>,
    rowvar: bool,
) -> Result<Array<T>> {
    let (mut c, squeeze) = cov_matrix(x, y, rowvar, 1, None, None)?;
    if squeeze {
        let val = c.as_slice()[0];
        return Array::from_vec(vec![val.divide(val)], &[]);
    }
    let n = c.shape()[0];
    let stddev: Vec<T> = (0..n).map(|i| c.as_slice()[i * n + i].sqrt()).collect();
    let one = T::from_f64(1.0);
    let neg_one = T::from_f64(-1.0);
    let s = c.as_mut_slice();
    for i in 0..n {
        for j in 0..n {
            let v = s[i * n + j].divide(stddev[i]).divide(stddev[j]);
            s[i * n + j] = if v.is_nan() {
                v
            } else if v < neg_one {
                neg_one
            } else if v > one {
                one
            } else {
                v
            };
        }
    }
    Ok(c)
}

// ---------------------------------------------------------------------------
// digitize
// ---------------------------------------------------------------------------

/// Checks bin monotonicity: `1` for non-decreasing, `-1` for non-increasing, `0` otherwise.
pub fn bins_monotonicity<T: PartialOrd>(bins: &[T]) -> i8 {
    if bins.is_empty() {
        return 0;
    }
    if bins.len() == 1 {
        return 1;
    }
    let mut inc = true;
    let mut dec = true;
    for w in bins.windows(2) {
        if w[0].partial_cmp(&w[1]).is_none_or(|o| o.is_gt()) {
            inc = false;
        }
        if w[0].partial_cmp(&w[1]).is_none_or(|o| o.is_lt()) {
            dec = false;
        }
    }
    if inc {
        1
    } else if dec {
        -1
    } else {
        0
    }
}

/// Finds bin indices for each element of `x` against monotonic `bins`.
///
/// # Safety
/// `x` and `out` must be valid for `shape`.
pub unsafe fn digitize_raw<T: Reduce>(
    bins: &[T],
    right: bool,
    shape: &[usize],
    x: (*const T, &[isize]),
    out: (*mut usize, &[isize]),
) -> Result<()> {
    let mono = bins_monotonicity(bins);
    if mono == 0 {
        return Err(Error::ShapeMismatch);
    }
    let side = if right { Side::Left } else { Side::Right };
    let n = bins.len();
    if mono == 1 {
        unsafe { search(n, |i| bins[i], side, shape, x, out) };
    } else {
        unsafe { search(n, |i| bins[n - 1 - i], side, shape, x, out) };
        unsafe { crate::kernels::walk::unary(shape, (out.0, out.1), out, |idx| n - idx) };
    }
    Ok(())
}

/// Indices of the bins to which each value in `x` belongs.
pub fn digitize<T: Reduce>(x: &impl AsView<T>, bins: &[T], right: bool) -> Result<Array<usize>> {
    let xv = x.as_view();
    if bins_monotonicity(bins) == 0 {
        return Err(Error::ShapeMismatch);
    }
    let mut out = Array::zeros(xv.shape())?;
    let so = out.view().layout.strides().to_vec();
    unsafe {
        digitize_raw(
            bins,
            right,
            xv.shape(),
            (xv.ptr, xv.layout.strides()),
            (out.as_mut_slice().as_mut_ptr(), &so),
        )?;
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// histogram_bin_edges, histogram2d, histogramdd
// ---------------------------------------------------------------------------

fn outer_edges<T: Float>(data: &[T], range: Option<(T, T)>) -> Result<(T, T)> {
    let (mut first, mut last) = if let Some((lo, hi)) = range {
        if lo.partial_cmp(&hi).is_none_or(|o| o.is_gt()) || !lo.isfinite() || !hi.isfinite() {
            return Err(Error::Empty);
        }
        (lo, hi)
    } else if data.is_empty() {
        (T::from_f64(0.0), T::from_f64(1.0))
    } else {
        let mut lo = data[0];
        let mut hi = data[0];
        for &v in data {
            if !v.isfinite() {
                return Err(Error::Empty);
            }
            if v < lo {
                lo = v;
            }
            if v > hi {
                hi = v;
            }
        }
        (lo, hi)
    };
    if first == last {
        let half = T::from_f64(0.5);
        first = first.subtract(half);
        last = last.add(half);
    }
    Ok((first, last))
}

fn f64_percentile_75_25(sorted: &[f64]) -> (f64, f64) {
    let at = |q: f64| {
        let pos = (sorted.len() - 1) as f64 * q;
        let lo = pos.floor() as usize;
        let hi = (lo + 1).min(sorted.len() - 1);
        let t = pos - lo as f64;
        sorted[lo] + (sorted[hi] - sorted[lo]) * t
    };
    (at(0.75), at(0.25))
}

fn estimate_bin_count<T: Float + Reduce>(
    data: &[T],
    bins: HistBins<'_, T>,
    first: T,
    last: T,
    has_range: bool,
) -> Result<(usize, bool)> {
    let trimmed: Vec<f64> = if has_range {
        data.iter()
            .copied()
            .filter(|&v| v >= first && v <= last)
            .map(Cast::cast)
            .collect()
    } else {
        data.iter().copied().map(Cast::cast).collect()
    };
    if trimmed.is_empty() {
        return Ok((1, false));
    }
    let n = trimmed.len();
    let n_f = n as f64;
    let ptp = {
        let (mut lo, mut hi) = (trimmed[0], trimmed[0]);
        for &v in &trimmed[1..] {
            if v < lo {
                lo = v;
            }
            if v > hi {
                hi = v;
            }
        }
        hi - lo
    };
    let std_dev = || {
        let mean = trimmed.iter().sum::<f64>() / n_f;
        let var = trimmed
            .iter()
            .map(|&v| (v - mean) * (v - mean))
            .sum::<f64>()
            / n_f;
        (mean, var.sqrt())
    };
    let fd_bw = || {
        let mut s = trimmed.clone();
        s.sort_by(f64::total_cmp);
        let (q75, q25) = f64_percentile_75_25(&s);
        2.0 * (q75 - q25) * n_f.powf(-1.0 / 3.0)
    };
    let sturges_bw = || ptp / (n_f.log2() + 1.0);
    let sqrt_bw = || ptp / n_f.sqrt();
    let scott_bw = || (24.0 * std::f64::consts::PI.sqrt() / n_f).powf(1.0 / 3.0) * std_dev().1;
    let rice_bw = || ptp / (2.0 * n_f.powf(1.0 / 3.0));
    let doane_bw = || {
        if n <= 2 {
            return 0.0;
        }
        let sg1 = (6.0 * (n_f - 2.0) / ((n_f + 1.0) * (n_f + 3.0))).sqrt();
        let (mean, sigma) = std_dev();
        if sigma <= 0.0 {
            return 0.0;
        }
        let g1 = trimmed
            .iter()
            .map(|&v| {
                let z = (v - mean) / sigma;
                z * z * z
            })
            .sum::<f64>()
            / n_f;
        ptp / (1.0 + n_f.log2() + (1.0 + g1.abs() / sg1).log2())
    };
    let mut stone_suboptimal = false;
    let width = match bins {
        HistBins::Auto => fd_bw().max(sqrt_bw() / 2.0).min(sturges_bw()),
        HistBins::Fd => fd_bw(),
        HistBins::Doane => doane_bw(),
        HistBins::Scott => scott_bw(),
        HistBins::Rice => rice_bw(),
        HistBins::Sturges => sturges_bw(),
        HistBins::Sqrt => sqrt_bw(),
        HistBins::Stone => {
            if n <= 1 || ptp == 0.0 {
                0.0
            } else {
                let lo: f64 = first.cast();
                let hi: f64 = last.cast();
                let upper = 100usize.max(n_f.sqrt() as usize);
                let mut best_k = 1;
                let mut best_j = f64::INFINITY;
                let mut counts = Vec::new();
                for nbins in 1..=upper {
                    counts.clear();
                    counts.resize(nbins, 0usize);
                    let width = hi - lo;
                    let bins_f = nbins as f64;
                    for &x in &trimmed {
                        if !(x >= lo && x <= hi) {
                            continue;
                        }
                        let mut bin = (((x - lo) / width) * bins_f) as usize;
                        if bin >= nbins {
                            bin = nbins - 1;
                        }
                        counts[bin] += 1;
                    }
                    let dot: f64 = counts
                        .iter()
                        .map(|&c| {
                            let p = c as f64 / n_f;
                            p * p
                        })
                        .sum();
                    let j = (2.0 - (n_f + 1.0) * dot) / (ptp / nbins as f64);
                    if j < best_j {
                        best_j = j;
                        best_k = nbins;
                    }
                }
                if best_k == upper {
                    stone_suboptimal = true;
                }
                ptp / best_k as f64
            }
        }
        HistBins::Count(_) | HistBins::Edges(_) => unreachable!(),
    };
    if width == 0.0 || !width.is_finite() {
        return Ok((1, stone_suboptimal));
    }
    let delta: f64 = last.subtract(first).cast();
    let count = (delta / width).ceil() as usize;
    Ok((count.max(1), stone_suboptimal))
}

/// Computes histogram bin edges for flattened `a`. Also returns whether `"stone"` hit its upper
/// bound (which emits a warning in NumPy).
pub fn histogram_bin_edges_checked<T: Float + Reduce>(
    a: &impl AsView<T>,
    bins: HistBins<'_, T>,
    range: Option<(T, T)>,
) -> Result<(Array<T>, bool)>
where
    f64: Cast<T>,
{
    if let HistBins::Edges(edges) = bins {
        if edges
            .windows(2)
            .any(|w| w[0] > w[1] || w[0].is_nan() || w[1].is_nan())
            || edges.last().is_some_and(|x| x.is_nan())
        {
            return Err(Error::ShapeMismatch);
        }
        return Ok((row(edges.to_vec()), false));
    }
    let flat = a.as_view().to_array();
    let (first, last) = outer_edges(flat.as_slice(), range)?;
    let (n_bins, warn) = match bins {
        HistBins::Count(0) => return Err(Error::Empty),
        HistBins::Count(k) => (k, false),
        _ => estimate_bin_count(flat.as_slice(), bins, first, last, range.is_some())?,
    };
    let edges = Array::linspace(first, last, n_bins + 1)?;
    if edges.as_slice().windows(2).any(|w| w[0] >= w[1]) {
        return Err(Error::Empty);
    }
    Ok((edges, warn))
}

/// Computes histogram bin edges for `a`.
pub fn histogram_bin_edges<T: Float + Reduce>(
    a: &impl AsView<T>,
    bins: HistBins<'_, T>,
    range: Option<(T, T)>,
) -> Result<Array<T>>
where
    f64: Cast<T>,
{
    histogram_bin_edges_checked(a, bins, range).map(|(e, _)| e)
}

/// Multi-dimensional histogram of `D` coordinate slices of equal length `N`.
pub fn histogramdd<T: Float + Reduce>(
    samples: &[View<'_, T>],
    bins: &[HistBins<'_, T>],
    range: Option<&[(T, T)]>,
    density: bool,
    weights: Option<&[f64]>,
) -> Result<(Array<f64>, Vec<Array<T>>)>
where
    f64: Cast<T>,
{
    let d = samples.len();
    if d == 0 || bins.len() != d {
        return Err(Error::ShapeMismatch);
    }
    if let Some(r) = range
        && r.len() != d
    {
        return Err(Error::ShapeMismatch);
    }
    let n = match samples[0].shape() {
        &[n] => n,
        _ => return Err(Error::ShapeMismatch),
    };
    for s in samples {
        if s.shape() != [n] {
            return Err(Error::ShapeMismatch);
        }
    }
    if let Some(w) = weights
        && w.len() != n
    {
        return Err(Error::ShapeMismatch);
    }

    let mut edges_list = Vec::with_capacity(d);
    let mut nbins = Vec::with_capacity(d);
    for i in 0..d {
        let r = range.map(|r| r[i]);
        let edges = match bins[i] {
            HistBins::Count(0) => return Err(Error::Empty),
            HistBins::Count(k) => histogram_bin_edges(&samples[i], HistBins::Count(k), r)?,
            HistBins::Edges(e) => {
                if e.len() < 2 || e.windows(2).any(|w| w[0] > w[1]) {
                    return Err(Error::ShapeMismatch);
                }
                row(e.to_vec())
            }
            other => histogram_bin_edges(&samples[i], other, r)?,
        };
        nbins.push(edges.shape()[0] - 1);
        edges_list.push(edges);
    }

    let total_bins: usize = nbins.iter().product();
    let mut hist = vec![0.0f64; total_bins];
    let mut strides = vec![1usize; d];
    for i in (0..d).rev().skip(1) {
        strides[i] = strides[i + 1] * nbins[i + 1];
    }

    let sample_ptrs: Vec<(*const T, isize)> = samples
        .iter()
        .map(|s| (s.ptr, s.layout.strides()[0]))
        .collect();

    for row_idx in 0..n {
        let mut flat_bin = 0usize;
        let mut inside = true;
        for dim in 0..d {
            // SAFETY: `samples[dim]` has length `n` and valid stride.
            let val = unsafe {
                *sample_ptrs[dim]
                    .0
                    .offset(row_idx as isize * sample_ptrs[dim].1)
            };
            let es = edges_list[dim].as_slice();
            let nb = nbins[dim];
            if !(val >= es[0] && val <= es[nb]) {
                inside = false;
                break;
            }
            let bin = if val == es[nb] {
                nb - 1
            } else {
                // Largest k such that es[k] <= val, bounded in 0..nb.
                let mut lo = 0;
                let mut hi = nb;
                while hi - lo > 1 {
                    let mid = lo + (hi - lo) / 2;
                    if es[mid] <= val {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                lo
            };
            flat_bin += bin * strides[dim];
        }
        if inside {
            hist[flat_bin] += weights.map_or(1.0, |w| w[row_idx]);
        }
    }

    if density {
        let total: f64 = hist.iter().sum();
        let dedges: Vec<Vec<f64>> = edges_list
            .iter()
            .map(|e| {
                e.as_slice()
                    .windows(2)
                    .map(|w| Cast::<f64>::cast(w[1].subtract(w[0])))
                    .collect()
            })
            .collect();
        for (idx, h) in hist.iter_mut().enumerate() {
            let mut vol = total;
            let mut rem = idx;
            for dim in 0..d {
                let b = rem / strides[dim];
                rem %= strides[dim];
                vol *= dedges[dim][b];
            }
            *h /= vol;
        }
    }

    let hist_arr = Array::from_vec(hist, &nbins)?;
    Ok((hist_arr, edges_list))
}

/// Bi-dimensional histogram of two 1-D arrays `x` and `y`.
pub fn histogram2d<T: Float + Reduce>(
    x: &impl AsView<T>,
    y: &impl AsView<T>,
    bins: [HistBins<'_, T>; 2],
    range: Option<[(T, T); 2]>,
    density: bool,
    weights: Option<&[f64]>,
) -> Result<(Array<f64>, Array<T>, Array<T>)>
where
    f64: Cast<T>,
{
    let (xv, yv) = (x.as_view(), y.as_view());
    let r = range.as_ref().map(|r| r.as_slice());
    let (h, mut edges) = histogramdd(&[xv, yv], &bins, r, density, weights)?;
    let yedges = edges.pop().unwrap();
    let xedges = edges.pop().unwrap();
    Ok((h, xedges, yedges))
}

// ---------------------------------------------------------------------------
// lexsort
// ---------------------------------------------------------------------------

/// Indirect stable sort on a sequence of key views of identical shape along `axis`.
pub fn lexsort<T: Reduce>(keys: &[View<'_, T>], axis: usize) -> Result<Array<usize>> {
    let Some(first) = keys.first() else {
        return Err(Error::Empty);
    };
    let shape = first.shape();
    if shape.is_empty() {
        return Err(Error::ShapeMismatch);
    }
    first.check_axis(axis)?;
    for k in &keys[1..] {
        if k.shape() != shape {
            return Err(Error::ShapeMismatch);
        }
    }
    let mut c_strides = [0isize; crate::MAX_NDIM];
    let mut step = 1isize;
    for i in (0..shape.len()).rev() {
        c_strides[i] = step;
        step *= shape[i] as isize;
    }
    let rank_vecs: Vec<Vec<u64>> = keys
        .iter()
        .map(|k| {
            let arr = k.to_array();
            arr.as_slice().iter().map(|&x| x.rank().into()).collect()
        })
        .collect();
    let cs = &c_strides[..shape.len()];
    let ptrs: Vec<(*const u64, &[isize])> = rank_vecs.iter().map(|v| (v.as_ptr(), cs)).collect();
    Ok(unsafe {
        Array::build(shape, |out, so| {
            lexsort_rows(shape, axis, &ptrs, (out, so));
        })
    })
}

/// Indirect stable sort using multiple `u64` rank keys along `axis`.
///
/// Each element of `key_ranks` is `(ptr, strides)` for one key array of shape `shape`, ordered from
/// least significant (`[0]`) to most significant (`[last]`).
///
/// # Safety
/// Every key in `key_ranks` must be valid for reads of `shape`, and `out` valid for writes of
/// `shape`.
pub unsafe fn lexsort_rows(
    shape: &[usize],
    axis: usize,
    key_ranks: &[(*const u64, &[isize])],
    out: (*mut usize, &[isize]),
) {
    let n = shape[axis];
    if n == 0 || key_ranks.is_empty() {
        return;
    }
    let k = key_ranks.len();
    let mut row_keys = vec![0u64; n * k];
    let mut idx = Vec::with_capacity(n);
    let so = out.1[axis];
    let ndim = shape.len();
    if shape.contains(&0) {
        return;
    }
    let mut index = vec![0usize; ndim];
    let mut at_out = 0isize;
    let mut at_keys = vec![0isize; k];
    loop {
        unsafe {
            let op = out.0.offset(at_out);
            for (key_idx, kr) in key_ranks.iter().enumerate() {
                let kp = kr.0.offset(at_keys[key_idx]);
                let sk = kr.1[axis];
                for i in 0..n {
                    row_keys[i * k + (k - 1 - key_idx)] = *kp.offset(i as isize * sk);
                }
            }
            idx.clear();
            idx.extend(0..n);
            idx.sort_by(|&a, &b| {
                let ka = &row_keys[a * k..(a + 1) * k];
                let kb = &row_keys[b * k..(b + 1) * k];
                ka.cmp(kb).then_with(|| a.cmp(&b))
            });
            for (i, &pos) in idx.iter().enumerate() {
                op.offset(i as isize * so).write(pos);
            }
        }
        let mut ax = ndim;
        loop {
            if ax == 0 {
                return;
            }
            ax -= 1;
            if ax == axis || shape[ax] <= 1 {
                continue;
            }
            index[ax] += 1;
            if index[ax] < shape[ax] {
                at_out += out.1[ax];
                for (key_idx, kr) in key_ranks.iter().enumerate() {
                    at_keys[key_idx] += kr.1[ax];
                }
                break;
            }
            let back = (shape[ax] - 1) as isize;
            index[ax] = 0;
            at_out -= back * out.1[ax];
            for (key_idx, kr) in key_ranks.iter().enumerate() {
                at_keys[key_idx] -= back * kr.1[ax];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// isin & 1D set operations
// ---------------------------------------------------------------------------

/// Writes `true` where `element` appears in `test_elements` (or `false` when `invert` is true).
///
/// # Safety
/// `element` and `out` must be valid for `shape`.
pub unsafe fn isin_raw<T: Reduce>(
    shape: &[usize],
    element: (*const T, &[isize]),
    test_elements: &[T],
    assume_unique: bool,
    invert: bool,
    out: (*mut RawBool, &[isize]),
) {
    // IEEE-754: NaN never equals anything, including NaN.
    let mut keys: Vec<T::Mask> = test_elements
        .iter()
        .copied()
        .filter(|x| !x.is_nan())
        .map(Reduce::rank)
        .collect();
    if keys.is_empty() {
        unsafe { unary(shape, element, out, |_| RawBool::from(invert)) };
        return;
    }
    if keys.len() <= 16 {
        unsafe {
            unary(shape, element, out, |x: T| {
                let hit = !x.is_nan() && {
                    let k = x.rank();
                    keys.contains(&k)
                };
                RawBool::from(hit ^ invert)
            });
        }
        return;
    }
    keys.sort_unstable();
    if !assume_unique {
        keys.dedup();
    }
    unsafe {
        unary(shape, element, out, |x: T| {
            let hit = !x.is_nan() && keys.binary_search(&x.rank()).is_ok();
            RawBool::from(hit ^ invert)
        });
    }
}

/// Boolean array of the same shape as `element` indicating membership in `test_elements`.
pub fn isin<T: Reduce>(
    element: &impl AsView<T>,
    test_elements: &impl AsView<T>,
    assume_unique: bool,
    invert: bool,
) -> Array<bool> {
    let ev = element.as_view();
    let tv = test_elements.as_view().to_array();
    // SAFETY: `isin_raw` initializes every element.
    unsafe {
        Array::build(ev.shape(), |out: *mut bool, so| {
            isin_raw(
                ev.shape(),
                (ev.ptr, ev.layout.strides()),
                tv.as_slice(),
                assume_unique,
                invert,
                (out.cast(), so),
            );
        })
    }
}

/// Core 1-D intersection of two slices, optionally returning indices into `a` and `b`.
pub fn intersect1d_raw<T: Reduce>(
    a: &[T],
    b: &[T],
    assume_unique: bool,
    with_indices: bool,
) -> (Vec<T>, Vec<usize>, Vec<usize>) {
    if !assume_unique {
        let (ua, ia, _, _) = distinct_all(a);
        let (ub, ib, _, _) = distinct_all(b);
        let (mut vals, mut out_ia, mut out_ib) = (Vec::new(), Vec::new(), Vec::new());
        let (mut i, mut j) = (0, 0);
        while i < ua.len() && j < ub.len() {
            let ka = ua[i].rank();
            let kb = ub[j].rank();
            match ka.cmp(&kb) {
                std::cmp::Ordering::Less => i += 1,
                std::cmp::Ordering::Greater => j += 1,
                std::cmp::Ordering::Equal => {
                    vals.push(ua[i]);
                    if with_indices {
                        out_ia.push(ia[i]);
                        out_ib.push(ib[j]);
                    }
                    i += 1;
                    j += 1;
                }
            }
        }
        return (vals, out_ia, out_ib);
    }
    let mut pa: Vec<(T::Mask, usize)> = a.iter().enumerate().map(|(i, &x)| (x.rank(), i)).collect();
    let mut pb: Vec<(T::Mask, usize)> = b.iter().enumerate().map(|(i, &x)| (x.rank(), i)).collect();
    pa.sort_unstable();
    pb.sort_unstable();
    let (mut vals, mut out_ia, mut out_ib) = (Vec::new(), Vec::new(), Vec::new());
    let (mut i, mut j) = (0, 0);
    while i < pa.len() && j < pb.len() {
        match pa[i].0.cmp(&pb[j].0) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                vals.push(a[pa[i].1]);
                if with_indices {
                    out_ia.push(pa[i].1);
                    out_ib.push(pb[j].1);
                }
                i += 1;
                j += 1;
            }
        }
    }
    (vals, out_ia, out_ib)
}

/// Sorted unique elements common to `ar1` and `ar2`, plus indices of first occurrences.
pub fn intersect1d<T: Reduce>(
    ar1: &impl AsView<T>,
    ar2: &impl AsView<T>,
    assume_unique: bool,
) -> (Array<T>, Array<usize>, Array<usize>) {
    let (a, b) = (ar1.as_view().to_array(), ar2.as_view().to_array());
    let (v, i1, i2) = intersect1d_raw(a.as_slice(), b.as_slice(), assume_unique, true);
    (row(v), row(i1), row(i2))
}

/// Sorted union of unique elements from `a` and `b`.
pub fn union1d_raw<T: Reduce>(a: &[T], b: &[T]) -> Vec<T> {
    let mut keys = Vec::with_capacity(a.len() + b.len());
    keys.extend(a.iter().map(|x| x.rank()));
    keys.extend(b.iter().map(|x| x.rank()));
    distinct::<T>(keys)
}

/// Sorted union of unique elements of `ar1` and `ar2`.
pub fn union1d<T: Reduce>(ar1: &impl AsView<T>, ar2: &impl AsView<T>) -> Array<T> {
    let (a, b) = (ar1.as_view().to_array(), ar2.as_view().to_array());
    row(union1d_raw(a.as_slice(), b.as_slice()))
}

/// Elements in `a` that are not in `b` (sorted unless `assume_unique` is true).
pub fn setdiff1d_raw<T: Reduce>(a: &[T], b: &[T], assume_unique: bool) -> Vec<T> {
    let mut b_keys: Vec<T::Mask> = b.iter().map(|x| x.rank()).collect();
    b_keys.sort_unstable();
    b_keys.dedup();
    if assume_unique {
        return a
            .iter()
            .copied()
            .filter(|x| b_keys.binary_search(&x.rank()).is_err())
            .collect();
    }
    let a_uniq = distinct::<T>(a.iter().map(|x| x.rank()).collect());
    a_uniq
        .into_iter()
        .filter(|x| b_keys.binary_search(&x.rank()).is_err())
        .collect()
}

/// Unique elements in `ar1` that are not in `ar2`.
pub fn setdiff1d<T: Reduce>(
    ar1: &impl AsView<T>,
    ar2: &impl AsView<T>,
    assume_unique: bool,
) -> Array<T> {
    let (a, b) = (ar1.as_view().to_array(), ar2.as_view().to_array());
    row(setdiff1d_raw(a.as_slice(), b.as_slice(), assume_unique))
}

/// Sorted exclusive-or of unique elements from `a` and `b`.
pub fn setxor1d_raw<T: Reduce>(a: &[T], b: &[T], assume_unique: bool) -> Vec<T> {
    let mut aux: Vec<T::Mask> = if assume_unique {
        let mut v = Vec::with_capacity(a.len() + b.len());
        v.extend(a.iter().map(|x| x.rank()));
        v.extend(b.iter().map(|x| x.rank()));
        v
    } else {
        let ua = distinct::<T>(a.iter().map(|x| x.rank()).collect());
        let ub = distinct::<T>(b.iter().map(|x| x.rank()).collect());
        let mut v = Vec::with_capacity(ua.len() + ub.len());
        v.extend(ua.iter().map(|x| x.rank()));
        v.extend(ub.iter().map(|x| x.rank()));
        v
    };
    aux.sort_unstable();
    let mut out = Vec::new();
    for run in aux.chunk_by(|x, y| x == y) {
        if run.len() == 1 {
            out.push(T::from_key(run[0]));
        }
    }
    out
}

/// Sorted elements that are in exactly one of `ar1` and `ar2`.
pub fn setxor1d<T: Reduce>(
    ar1: &impl AsView<T>,
    ar2: &impl AsView<T>,
    assume_unique: bool,
) -> Array<T> {
    let (a, b) = (ar1.as_view().to_array(), ar2.as_view().to_array());
    row(setxor1d_raw(a.as_slice(), b.as_slice(), assume_unique))
}

// ---------------------------------------------------------------------------
// Array API unique_* helpers
// ---------------------------------------------------------------------------

/// Unique values, indices, inverse indices, and counts (Array API `unique_all`).
pub fn unique_all<T: Reduce>(a: &impl AsView<T>) -> Unique<T> {
    a.as_view().unique_all()
}

/// Unique values and counts (Array API `unique_counts`).
pub fn unique_counts<T: Reduce>(a: &impl AsView<T>) -> (Array<T>, Array<usize>) {
    let flat = a.as_view().to_array();
    let (vals, counts) = distinct_counts::<T>(flat.as_slice().iter().map(|x| x.rank()).collect());
    (row(vals), row(counts))
}

/// Unique values and inverse indices (Array API `unique_inverse`).
pub fn unique_inverse<T: Reduce>(a: &impl AsView<T>) -> (Array<T>, Array<usize>) {
    let v = a.as_view();
    let flat = v.to_array();
    let (vals, _, inv, _) = distinct_all(flat.as_slice());
    (
        row(vals),
        Array::from_vec(inv, v.shape()).expect("one for each element"),
    )
}

/// Unique values (Array API `unique_values`).
pub fn unique_values<T: Reduce>(a: &impl AsView<T>) -> Array<T> {
    a.as_view().unique()
}
