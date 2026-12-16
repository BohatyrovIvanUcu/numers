//! New arrays from nothing but a few numbers, and shaped constructors.

use std::f64::consts::PI;

use crate::kernels::typed::{Array, AsView};
use crate::kernels::walk;
use crate::{Cast, Element, Error, Float, MAX_NDIM, Number, Reduce, Result};

/// Axis ordering convention for [`meshgrid`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Indexing {
    /// Cartesian indexing: first two axes are swapped (`(N2, N1, N3, ...)`).
    Xy,
    /// Matrix indexing: axes keep input order (`(N1, N2, N3, ...)`).
    Ij,
}

impl<T: Element> Array<T> {
    /// An array of copies of `value`.
    pub fn full(shape: &[usize], value: T) -> Result<Self> {
        let mut a = Self::zeros(shape)?;
        a.as_mut_slice().fill(value);
        Ok(a)
    }

    /// An array of ones (`true` for `bool`).
    pub fn ones(shape: &[usize]) -> Result<Self>
    where
        bool: Cast<T>,
    {
        Self::full(shape, true.cast())
    }

    /// An array of zeros with the same shape as `other`.
    ///
    /// ```
    /// # use numers::Array;
    /// let a = Array::from_vec(vec![1.0, 2.0, 3.0, 4.0], &[2, 2])?;
    /// let z = Array::<i32>::zeros_like(&a)?;
    /// assert_eq!(z.shape(), &[2, 2]);
    /// assert_eq!(z.as_slice(), &[0, 0, 0, 0]);
    /// # Ok::<(), numers::Error>(())
    /// ```
    pub fn zeros_like<U>(other: impl AsView<U>) -> Result<Self> {
        Self::zeros(other.as_view().shape())
    }

    /// An array of ones (`true` for `bool`) with the same shape as `other`.
    ///
    /// ```
    /// # use numers::Array;
    /// let a = Array::from_vec(vec![1.0, 2.0, 3.0], &[3])?;
    /// assert_eq!(Array::<i32>::ones_like(&a)?.as_slice(), &[1, 1, 1]);
    /// # Ok::<(), numers::Error>(())
    /// ```
    pub fn ones_like<U>(other: impl AsView<U>) -> Result<Self>
    where
        bool: Cast<T>,
    {
        Self::ones(other.as_view().shape())
    }

    /// An array of copies of `value` with the same shape as `other`.
    ///
    /// ```
    /// # use numers::Array;
    /// let a = Array::<f64>::zeros(&[2, 2])?;
    /// assert_eq!(Array::full_like(&a, 7)?.as_slice(), &[7, 7, 7, 7]);
    /// # Ok::<(), numers::Error>(())
    /// ```
    pub fn full_like<U>(other: impl AsView<U>, value: T) -> Result<Self> {
        Self::full(other.as_view().shape(), value)
    }

    /// The identity matrix with `n` rows.
    ///
    /// ```
    /// # use numers::Array;
    /// assert_eq!(Array::<f64>::eye(2)?.as_slice(), &[1.0, 0.0, 0.0, 1.0]);
    /// # Ok::<(), numers::Error>(())
    /// ```
    pub fn eye(n: usize) -> Result<Self>
    where
        bool: Cast<T>,
    {
        Self::eye_rect(n, n, 0)
    }

    /// The square identity matrix with `n` rows.
    ///
    /// ```
    /// # use numers::Array;
    /// assert_eq!(Array::<i32>::identity(2)?.as_slice(), &[1, 0, 0, 1]);
    /// # Ok::<(), numers::Error>(())
    /// ```
    pub fn identity(n: usize) -> Result<Self>
    where
        bool: Cast<T>,
    {
        Self::eye_rect(n, n, 0)
    }

    /// A 2-D array of shape `(n, m)` with ones on the `k`-th diagonal and zeros elsewhere.
    ///
    /// ```
    /// # use numers::Array;
    /// let a = Array::<i32>::eye_rect(2, 3, 1)?;
    /// assert_eq!(a.as_slice(), &[0, 1, 0, 0, 0, 1]);
    /// # Ok::<(), numers::Error>(())
    /// ```
    pub fn eye_rect(n: usize, m: usize, k: isize) -> Result<Self>
    where
        bool: Cast<T>,
    {
        let mut a = Self::zeros(&[n, m])?;
        let strides = [m as isize, 1];
        // SAFETY: `a` has shape `[n, m]` and row-major strides `[m, 1]`.
        unsafe {
            eye_raw(
                n,
                m,
                k,
                (a.as_mut_slice().as_mut_ptr(), &strides),
                true.cast(),
            )
        };
        Ok(a)
    }

    /// A 2-D array of shape `(n, m)` with ones at and below the `k`-th diagonal.
    ///
    /// ```
    /// # use numers::Array;
    /// let a = Array::<i32>::tri(3, 3, 0)?;
    /// assert_eq!(a.as_slice(), &[1, 0, 0, 1, 1, 0, 1, 1, 1]);
    /// # Ok::<(), numers::Error>(())
    /// ```
    pub fn tri(n: usize, m: usize, k: isize) -> Result<Self>
    where
        bool: Cast<T>,
    {
        let mut a = Self::zeros(&[n, m])?;
        let strides = [m as isize, 1];
        // SAFETY: `a` has shape `[n, m]` and row-major strides `[m, 1]`.
        unsafe {
            tri_raw(
                n,
                m,
                k,
                (a.as_mut_slice().as_mut_ptr(), &strides),
                T::default(),
                true.cast(),
            );
        }
        Ok(a)
    }
}

impl<T: Number + Reduce + Cast<f64>> Array<T>
where
    i64: Cast<T>,
{
    /// The numbers from `start` up to, but without, `stop`.
    ///
    /// With a step that is not exact, such as 0.1, rounding may add one element; use
    /// [`Array::linspace`] if the number of elements matters.
    ///
    /// ```
    /// # use numers::{Array, Error};
    /// assert_eq!(Array::arange(5, 0, -2)?.as_slice(), &[5, 3, 1]);
    /// assert_eq!(Array::arange(0.0, 1.0, 0.25)?.as_slice(), &[0.0, 0.25, 0.5, 0.75]);
    /// assert_eq!(Array::arange(0, 5, 0).unwrap_err(), Error::ZeroStep);
    /// # Ok::<(), numers::Error>(())
    /// ```
    pub fn arange(start: T, stop: T, step: T) -> Result<Self> {
        let zero = T::default();
        if step == zero {
            return Err(Error::ZeroStep);
        }
        let mut data = Vec::new();
        if T::FLOAT {
            let length = |x: T| Cast::<f64>::cast(x);
            let n = ((length(stop) - length(start)) / length(step)).ceil();
            if !n.is_finite() {
                return Err(Error::LengthMismatch {
                    data: 0,
                    shape: usize::MAX,
                });
            }
            // NumPy's formula: the step is what the first two elements really differ by.
            let delta = start.add(step).subtract(start);
            data.extend((0..n as i64).map(|i| match i {
                1 => start.add(step),
                _ => start.add(i.cast().multiply(delta)),
            }));
        } else {
            let mut x = start;
            while if step > zero { x < stop } else { x > stop } {
                data.push(x);
                let next = x.add(step);
                if (next > x) != (step > zero) {
                    break; // wrapped around
                }
                x = next;
            }
        }
        let n = data.len();
        Self::from_vec(data, &[n])
    }
}

impl<T: Float + Cast<f64>> Array<T>
where
    f64: Cast<T>,
{
    /// `n` evenly spaced numbers from `start` to `stop`, both included.
    ///
    /// ```
    /// # use numers::Array;
    /// assert_eq!(Array::linspace(0.0, 1.0, 5)?.as_slice(), &[0.0, 0.25, 0.5, 0.75, 1.0]);
    /// # Ok::<(), numers::Error>(())
    /// ```
    pub fn linspace(start: T, stop: T, n: usize) -> Result<Self> {
        Self::linspace_with(start, stop, n, true).map(|(a, _)| a)
    }

    /// `n` evenly spaced numbers from `start` to `stop`, returning the array and step size.
    ///
    /// ```
    /// # use numers::Array;
    /// let (a, step) = Array::linspace_with(0.0, 1.0, 4, false)?;
    /// assert_eq!(a.as_slice(), &[0.0, 0.25, 0.5, 0.75]);
    /// assert_eq!(step, 0.25);
    /// # Ok::<(), numers::Error>(())
    /// ```
    pub fn linspace_with(start: T, stop: T, n: usize, endpoint: bool) -> Result<(Self, f64)> {
        let mut buf = vec![0.0; n];
        let step = linspace_f64(start.cast(), stop.cast(), n, endpoint, &mut buf);
        let data = buf.into_iter().map(Cast::cast).collect();
        Ok((Self::from_vec(data, &[n])?, step))
    }

    /// `n` numbers spaced evenly on a log scale from `base^start` to `base^stop`.
    ///
    /// ```
    /// # use numers::Array;
    /// let a = Array::<f64>::logspace(0.0, 3.0, 4, true, 10.0)?;
    /// assert_eq!(a.as_slice(), &[1.0, 10.0, 100.0, 1000.0]);
    /// # Ok::<(), numers::Error>(())
    /// ```
    pub fn logspace(start: T, stop: T, n: usize, endpoint: bool, base: f64) -> Result<Self> {
        let mut buf = vec![0.0; n];
        logspace_f64(start.cast(), stop.cast(), n, endpoint, base, &mut buf);
        let data = buf.into_iter().map(Cast::cast).collect();
        Self::from_vec(data, &[n])
    }

    /// `n` numbers spaced evenly on a geometric scale from `start` to `stop`.
    ///
    /// ```
    /// # use numers::Array;
    /// let a = Array::<f64>::geomspace(1.0, 1000.0, 4, true)?;
    /// assert_eq!(a.as_slice(), &[1.0, 10.0, 100.0, 1000.0]);
    /// # Ok::<(), numers::Error>(())
    /// ```
    pub fn geomspace(start: T, stop: T, n: usize, endpoint: bool) -> Result<Self> {
        let mut buf = vec![0.0; n];
        geomspace_f64(start.cast(), stop.cast(), n, endpoint, &mut buf)?;
        let data = buf.into_iter().map(Cast::cast).collect();
        Self::from_vec(data, &[n])
    }
}

/// Lower triangle of an array: elements above the `k`-th diagonal are zeroed.
///
/// ```
/// # use numers::{Array, tril};
/// let a = Array::from_vec(vec![1, 2, 3, 4], &[2, 2])?;
/// assert_eq!(tril(&a, 0)?.as_slice(), &[1, 0, 3, 4]);
/// # Ok::<(), numers::Error>(())
/// ```
pub fn tril<T: Element>(m: impl AsView<T>, k: isize) -> Result<Array<T>> {
    tri_mask(m, k, false)
}

/// Upper triangle of an array: elements below the `k`-th diagonal are zeroed.
///
/// ```
/// # use numers::{Array, triu};
/// let a = Array::from_vec(vec![1, 2, 3, 4], &[2, 2])?;
/// assert_eq!(triu(&a, 0)?.as_slice(), &[1, 2, 0, 4]);
/// # Ok::<(), numers::Error>(())
/// ```
pub fn triu<T: Element>(m: impl AsView<T>, k: isize) -> Result<Array<T>> {
    tri_mask(m, k, true)
}

fn tri_mask<T: Element>(m: impl AsView<T>, k: isize, upper: bool) -> Result<Array<T>> {
    let v = m.as_view();
    let shape = v.shape();
    if shape.is_empty() {
        return Err(Error::ShapeMismatch);
    }
    let out_shape = if shape.len() == 1 {
        vec![shape[0], shape[0]]
    } else {
        shape.to_vec()
    };
    let mut out = Array::zeros(&out_shape)?;
    let out_view = out.view();
    let out_strides = out_view.layout.strides().to_vec();
    // SAFETY: `v` and `out` have valid pointers and matching shapes (`[n]` -> `[n, n]`).
    unsafe {
        tril_raw(
            shape,
            (v.ptr, v.layout.strides()),
            (out.as_mut_slice().as_mut_ptr(), &out_strides),
            k,
            upper,
            T::default(),
        );
    }
    Ok(out)
}

/// Extracts the `k`-th diagonal of a 2-D array, or constructs a 2-D diagonal array from a 1-D array.
///
/// ```
/// # use numers::{Array, diag};
/// let v = Array::from_vec(vec![1, 2], &[2])?;
/// let m = diag(&v, 0)?;
/// assert_eq!(m.as_slice(), &[1, 0, 0, 2]);
/// assert_eq!(diag(&m, 0)?.as_slice(), &[1, 2]);
/// # Ok::<(), numers::Error>(())
/// ```
pub fn diag<T: Element>(v: impl AsView<T>, k: isize) -> Result<Array<T>> {
    let view = v.as_view();
    let shape = view.shape();
    match *shape {
        [len] => {
            let n = len + k.unsigned_abs();
            let mut out = Array::zeros(&[n, n])?;
            let strides = [n as isize, 1];
            // SAFETY: `view` is 1-D with `len` elements and `out` has shape `[n, n]`.
            unsafe {
                diag_1d_raw(
                    len,
                    (view.ptr, view.layout.strides()[0]),
                    k,
                    (out.as_mut_slice().as_mut_ptr(), &strides),
                );
            }
            Ok(out)
        }
        [rows, cols] => {
            let (r0, c0, len) = diag_span(rows, cols, k);
            let strides = view.layout.strides();
            let mut data = Vec::with_capacity(len);
            let start = r0 as isize * strides[0] + c0 as isize * strides[1];
            let step = strides[0] + strides[1];
            for i in 0..len {
                // SAFETY: `(r0 + i, c0 + i)` is inside `[rows, cols]`.
                data.push(unsafe { *view.ptr.offset(start + i as isize * step) });
            }
            Array::from_vec(data, &[len])
        }
        _ => Err(Error::ShapeMismatch),
    }
}

/// Creates a 2-D array with the flattened input as its `k`-th diagonal.
///
/// ```
/// # use numers::{Array, diagflat};
/// let a = Array::from_vec(vec![1, 2, 3, 4], &[2, 2])?;
/// let d = diagflat(&a, 0)?;
/// assert_eq!(d.shape(), &[4, 4]);
/// assert_eq!(d.as_slice()[0], 1);
/// assert_eq!(d.as_slice()[5], 2);
/// # Ok::<(), numers::Error>(())
/// ```
pub fn diagflat<T: Element>(v: impl AsView<T>, k: isize) -> Result<Array<T>> {
    let view = v.as_view();
    let shape = view.shape();
    let len: usize = shape.iter().product();
    let n = len + k.unsigned_abs();
    let mut out = Array::zeros(&[n, n])?;
    let strides = [n as isize, 1];
    // SAFETY: `view` is valid for `shape` and `out` has shape `[n, n]`.
    unsafe {
        diag_flat_raw(
            shape,
            (view.ptr, view.layout.strides()),
            k,
            (out.as_mut_slice().as_mut_ptr(), &strides),
        );
    }
    Ok(out)
}

/// Vandermonde matrix of 1-D input `x`.
///
/// ```
/// # use numers::{Array, vander};
/// let x = Array::from_vec(vec![1, 2, 3], &[3])?;
/// assert_eq!(vander(&x, Some(3), false)?.as_slice(), &[1, 1, 1, 4, 2, 1, 9, 3, 1]);
/// assert_eq!(vander(&x, Some(3), true)?.as_slice(), &[1, 1, 1, 1, 2, 4, 1, 3, 9]);
/// # Ok::<(), numers::Error>(())
/// ```
pub fn vander<T: Number>(x: impl AsView<T>, n: Option<usize>, increasing: bool) -> Result<Array<T>>
where
    bool: Cast<T>,
{
    let view = x.as_view();
    let &[len] = view.shape() else {
        return Err(Error::ShapeMismatch);
    };
    let cols = n.unwrap_or(len);
    let mut out = Array::zeros(&[len, cols])?;
    let strides = [cols as isize, 1];
    // SAFETY: `view` is 1-D with `len` elements and `out` has shape `[len, cols]`.
    unsafe {
        vander_raw(
            len,
            cols,
            (view.ptr, view.layout.strides()[0]),
            (out.as_mut_slice().as_mut_ptr(), &strides),
            true.cast(),
            increasing,
        );
    }
    Ok(out)
}

/// Coordinate matrices from coordinate vectors.
///
/// ```
/// # use numers::{Array, Indexing, meshgrid};
/// let x = Array::from_vec(vec![1, 2], &[2])?;
/// let y = Array::from_vec(vec![10, 20, 30], &[3])?;
/// let g = meshgrid(&[&x, &y], Indexing::Xy, false)?;
/// assert_eq!(g[0].shape(), &[3, 2]);
/// assert_eq!(g[0].as_slice(), &[1, 2, 1, 2, 1, 2]);
/// assert_eq!(g[1].as_slice(), &[10, 10, 20, 20, 30, 30]);
/// # Ok::<(), numers::Error>(())
/// ```
pub fn meshgrid<T: Element, A: AsView<T>>(
    arrays: &[A],
    indexing: Indexing,
    sparse: bool,
) -> Result<Vec<Array<T>>> {
    let ndim = arrays.len();
    if ndim == 0 {
        return Ok(Vec::new());
    }
    if ndim > MAX_NDIM {
        return Err(Error::TooManyDims(ndim));
    }
    let views: Vec<_> = arrays.iter().map(|a| a.as_view()).collect();
    let mut flat_vecs = Vec::with_capacity(ndim);
    let mut lens = Vec::with_capacity(ndim);
    for v in &views {
        let len: usize = v.shape().iter().product();
        lens.push(len);
        let mut buf = Vec::with_capacity(len);
        let s = v.layout.strides();
        let last = v.shape().last().copied().unwrap_or(1);
        let step = s.last().copied().unwrap_or(0);
        walk::lines(v.shape(), [s], |_, [off]| {
            for i in 0..last {
                // SAFETY: `v` covers `v.shape()`.
                buf.push(unsafe { *v.ptr.offset(off + i as isize * step) });
            }
        });
        flat_vecs.push(buf);
    }
    let axis_of = |i: usize| match (indexing, ndim > 1, i) {
        (Indexing::Xy, true, 0) => 1,
        (Indexing::Xy, true, 1) => 0,
        _ => i,
    };
    let mut full_shape = vec![1usize; ndim];
    for (i, &len) in lens.iter().enumerate() {
        full_shape[axis_of(i)] = len;
    }
    let mut results = Vec::with_capacity(ndim);
    for (i, buf) in flat_vecs.iter().enumerate() {
        let mut one_shape = vec![1usize; ndim];
        let ax = axis_of(i);
        one_shape[ax] = lens[i];
        if sparse {
            results.push(Array::from_vec(buf.clone(), &one_shape)?);
        } else {
            let mut in_strides = vec![0isize; ndim];
            in_strides[ax] = if lens[i] > 1 { 1 } else { 0 };
            let mut out = Array::zeros(&full_shape)?;
            let out_strides = out.view().layout.strides().to_vec();
            // SAFETY: `buf` has `lens[i]` elements and `in_strides` broadcasts to `full_shape`.
            unsafe {
                walk::unary(
                    &full_shape,
                    (buf.as_ptr(), &in_strides),
                    (out.as_mut_slice().as_mut_ptr(), &out_strides),
                    |x| x,
                );
            }
            results.push(out);
        }
    }
    Ok(results)
}

/// Grid of indices of shape `(dimensions.len(), d0, d1, ...)`.
///
/// ```
/// # use numers::{Array, indices};
/// let g: Array<i64> = indices(&[2, 3])?;
/// assert_eq!(g.shape(), &[2, 2, 3]);
/// assert_eq!(g.as_slice(), &[0, 0, 0, 1, 1, 1, 0, 1, 2, 0, 1, 2]);
/// # Ok::<(), numers::Error>(())
/// ```
pub fn indices<T: Number>(dimensions: &[usize]) -> Result<Array<T>>
where
    i64: Cast<T>,
{
    let n = dimensions.len();
    let mut shape = Vec::with_capacity(n + 1);
    shape.push(n);
    shape.extend_from_slice(dimensions);
    let mut out = Array::zeros(&shape)?;
    if n == 0 {
        return Ok(out);
    }
    let elem_stride = out.view().layout.strides()[1..].to_vec();
    let plane: usize = dimensions.iter().product();
    let data = out.as_mut_slice();
    for i in 0..n {
        let slice = &mut data[i * plane..(i + 1) * plane];
        // SAFETY: `slice` holds `plane` elements matching `dimensions` and `elem_stride`.
        unsafe {
            indices_raw(dimensions, i, (slice.as_mut_ptr(), &elem_stride), |x| {
                (x as i64).cast()
            });
        }
    }
    Ok(out)
}

/// Sparse tuple of coordinate index arrays for each dimension.
///
/// ```
/// # use numers::indices_sparse;
/// let g = indices_sparse::<i64>(&[2, 3])?;
/// assert_eq!(g[0].shape(), &[2, 1]);
/// assert_eq!(g[1].shape(), &[1, 3]);
/// # Ok::<(), numers::Error>(())
/// ```
pub fn indices_sparse<T: Number>(dimensions: &[usize]) -> Result<Vec<Array<T>>>
where
    i64: Cast<T>,
{
    let n = dimensions.len();
    if n > MAX_NDIM {
        return Err(Error::TooManyDims(n));
    }
    let mut out = Vec::with_capacity(n);
    for (i, &dim) in dimensions.iter().enumerate() {
        let mut shape = vec![1usize; n];
        shape[i] = dim;
        let data: Vec<T> = (0..dim).map(|x| (x as i64).cast()).collect();
        out.push(Array::from_vec(data, &shape)?);
    }
    Ok(out)
}

/// Row and column indices for the lower triangle of an `(n, m)` array.
///
/// ```
/// # use numers::tril_indices;
/// let (r, c) = tril_indices(2, 0, 2)?;
/// assert_eq!(r.as_slice(), &[0, 1, 1]);
/// assert_eq!(c.as_slice(), &[0, 0, 1]);
/// # Ok::<(), numers::Error>(())
/// ```
pub fn tril_indices(n: usize, k: isize, m: usize) -> Result<(Array<isize>, Array<isize>)> {
    tri_indices(n, m, k, false)
}

/// Row and column indices for the lower triangle of a 2-D array.
pub fn tril_indices_from<T>(arr: impl AsView<T>, k: isize) -> Result<(Array<isize>, Array<isize>)> {
    let &[n, m] = arr.as_view().shape() else {
        return Err(Error::ShapeMismatch);
    };
    tril_indices(n, k, m)
}

/// Row and column indices for the upper triangle of an `(n, m)` array.
///
/// ```
/// # use numers::triu_indices;
/// let (r, c) = triu_indices(2, 0, 2)?;
/// assert_eq!(r.as_slice(), &[0, 0, 1]);
/// assert_eq!(c.as_slice(), &[0, 1, 1]);
/// # Ok::<(), numers::Error>(())
/// ```
pub fn triu_indices(n: usize, k: isize, m: usize) -> Result<(Array<isize>, Array<isize>)> {
    tri_indices(n, m, k, true)
}

/// Row and column indices for the upper triangle of a 2-D array.
pub fn triu_indices_from<T>(arr: impl AsView<T>, k: isize) -> Result<(Array<isize>, Array<isize>)> {
    let &[n, m] = arr.as_view().shape() else {
        return Err(Error::ShapeMismatch);
    };
    triu_indices(n, k, m)
}

fn tri_indices(n: usize, m: usize, k: isize, upper: bool) -> Result<(Array<isize>, Array<isize>)> {
    let count = tri_indices_count(n, m, k, upper);
    let mut rows = vec![0isize; count];
    let mut cols = vec![0isize; count];
    // SAFETY: `rows` and `cols` both have length `count`.
    unsafe {
        tri_indices_fill(n, m, k, upper, rows.as_mut_ptr(), cols.as_mut_ptr(), |x| {
            x as isize
        })
    };
    Ok((
        Array::from_vec(rows, &[count])?,
        Array::from_vec(cols, &[count])?,
    ))
}

/// Indices to access the main diagonal of an `n`-sided array with `ndim` dimensions.
///
/// ```
/// # use numers::diag_indices;
/// let d = diag_indices(3, 2)?;
/// assert_eq!(d.len(), 2);
/// assert_eq!(d[0].as_slice(), &[0, 1, 2]);
/// # Ok::<(), numers::Error>(())
/// ```
pub fn diag_indices(n: usize, ndim: usize) -> Result<Vec<Array<isize>>> {
    let idx = Array::from_vec((0..n as isize).collect(), &[n])?;
    Ok(vec![idx; ndim])
}

/// Indices to access the main diagonal of an array with equal-length dimensions (`ndim >= 2`).
pub fn diag_indices_from<T>(arr: impl AsView<T>) -> Result<Vec<Array<isize>>> {
    let view = arr.as_view();
    let shape = view.shape();
    if shape.len() < 2 {
        return Err(Error::ShapeMismatch);
    }
    if shape.windows(2).any(|w| w[0] != w[1]) {
        return Err(Error::InvalidValue);
    }
    diag_indices(shape[0], shape.len())
}

macro_rules! windows {
    ($($name:ident => $raw:ident, $doc:literal;)*) => {$(
        #[doc = $doc]
        pub fn $name(m: usize) -> Result<Array<f64>> {
            let mut out = vec![0.0; m];
            $raw(m, &mut out);
            Array::from_vec(out, &[m])
        }
    )*};
}

windows! {
    bartlett => window_bartlett, "Bartlett window of length `m`.\n\n```\n# use numers::bartlett;\nassert_eq!(bartlett(3)?.as_slice(), &[0.0, 1.0, 0.0]);\n# Ok::<(), numers::Error>(())\n```";
    blackman => window_blackman, "Blackman window of length `m`.";
    hamming => window_hamming, "Hamming window of length `m`.";
    hanning => window_hanning, "Hanning (Hann) window of length `m`.";
}

/// Kaiser window of length `m` with shape parameter `beta`.
///
/// ```
/// # use numers::kaiser;
/// assert_eq!(kaiser(3, 0.0)?.as_slice(), &[1.0, 1.0, 1.0]);
/// # Ok::<(), numers::Error>(())
/// ```
pub fn kaiser(m: usize, beta: f64) -> Result<Array<f64>> {
    let mut out = vec![0.0; m];
    window_kaiser(m, beta, &mut out);
    Array::from_vec(out, &[m])
}

/// Returns `(row_start, col_start, length)` of the `k`-th diagonal of a `rows x cols` matrix.
pub(crate) fn diag_span(rows: usize, cols: usize, k: isize) -> (usize, usize, usize) {
    if k >= 0 {
        let c = k.unsigned_abs();
        if c >= cols {
            (0, cols, 0)
        } else {
            (0, c, rows.min(cols - c))
        }
    } else {
        let r = k.unsigned_abs();
        if r >= rows {
            (rows, 0, 0)
        } else {
            (r, 0, (rows - r).min(cols))
        }
    }
}

/// Writes `one` on the `k`-th diagonal of an `(n, m)` matrix already filled with zeros.
///
/// # Safety
/// `out.0` must point to a valid `(n, m)` buffer with element strides `out.1`.
pub unsafe fn eye_raw<T: Copy>(n: usize, m: usize, k: isize, out: (*mut T, &[isize]), one: T) {
    let (r0, c0, len) = diag_span(n, m, k);
    let (s0, s1) = (out.1[0], out.1[1]);
    let start = r0 as isize * s0 + c0 as isize * s1;
    let step = s0 + s1;
    for i in 0..len {
        unsafe { out.0.offset(start + i as isize * step).write(one) };
    }
}

/// Fills an `(n, m)` matrix with `one` at/below the `k`-th diagonal and `zero` above.
///
/// # Safety
/// `out.0` must point to a valid `(n, m)` buffer with element strides `out.1`.
pub unsafe fn tri_raw<T: Copy>(
    n: usize,
    m: usize,
    k: isize,
    out: (*mut T, &[isize]),
    zero: T,
    one: T,
) {
    let (s0, s1) = (out.1[0], out.1[1]);
    for r in 0..n {
        let cut = (r as i128 + k as i128 + 1).clamp(0, m as i128) as usize;
        let row = r as isize * s0;
        for c in 0..cut {
            unsafe { out.0.offset(row + c as isize * s1).write(one) };
        }
        for c in cut..m {
            unsafe { out.0.offset(row + c as isize * s1).write(zero) };
        }
    }
}

/// Copies `a` into `out`, zeroing elements above (`upper=false`) or below (`upper=true`) diagonal `k`.
/// If `shape.len() == 1`, `out` has shape `[shape[0], shape[0]]`.
///
/// # Safety
/// `a` and `out` must be valid for reads/writes with the specified strides.
pub unsafe fn tril_raw<T: Copy>(
    shape: &[usize],
    a: (*const T, &[isize]),
    out: (*mut T, &[isize]),
    k: isize,
    upper: bool,
    zero: T,
) {
    let ndim = shape.len();
    if ndim == 1 {
        let n = shape[0];
        let sa = a.1[0];
        let (so0, so1) = (out.1[0], out.1[1]);
        for r in 0..n {
            let cut =
                (r as i128 + k as i128 + if upper { 0 } else { 1 }).clamp(0, n as i128) as usize;
            let row = r as isize * so0;
            if upper {
                for c in 0..cut {
                    unsafe { out.0.offset(row + c as isize * so1).write(zero) };
                }
                for c in cut..n {
                    let v = unsafe { *a.0.offset(c as isize * sa) };
                    unsafe { out.0.offset(row + c as isize * so1).write(v) };
                }
            } else {
                for c in 0..cut {
                    let v = unsafe { *a.0.offset(c as isize * sa) };
                    unsafe { out.0.offset(row + c as isize * so1).write(v) };
                }
                for c in cut..n {
                    unsafe { out.0.offset(row + c as isize * so1).write(zero) };
                }
            }
        }
        return;
    }
    let cols = shape[ndim - 1];
    let sa_col = a.1[ndim - 1];
    let so_col = out.1[ndim - 1];
    walk::lines(shape, [a.1, out.1], |idx, [oa, oo]| {
        let r = idx[ndim - 2] as i128;
        let cut = (r + k as i128 + if upper { 0 } else { 1 }).clamp(0, cols as i128) as usize;
        if upper {
            for c in 0..cut {
                unsafe { out.0.offset(oo + c as isize * so_col).write(zero) };
            }
            for c in cut..cols {
                let val = unsafe { *a.0.offset(oa + c as isize * sa_col) };
                unsafe { out.0.offset(oo + c as isize * so_col).write(val) };
            }
        } else {
            for c in 0..cut {
                let val = unsafe { *a.0.offset(oa + c as isize * sa_col) };
                unsafe { out.0.offset(oo + c as isize * so_col).write(val) };
            }
            for c in cut..cols {
                unsafe { out.0.offset(oo + c as isize * so_col).write(zero) };
            }
        }
    });
}

/// Writes 1-D `v` along the `k`-th diagonal of a square matrix already filled with zeros.
///
/// # Safety
/// `v.0` must point to `len` elements separated by `v.1`; `out` must point to an `(n, n)` matrix
/// where `n = len + k.unsigned_abs()`.
pub unsafe fn diag_1d_raw<T: Copy>(
    len: usize,
    v: (*const T, isize),
    k: isize,
    out: (*mut T, &[isize]),
) {
    let (r0, c0) = if k >= 0 {
        (0, k.unsigned_abs())
    } else {
        (k.unsigned_abs(), 0)
    };
    let (s0, s1) = (out.1[0], out.1[1]);
    let start = r0 as isize * s0 + c0 as isize * s1;
    let step = s0 + s1;
    for i in 0..len {
        unsafe {
            let val = *v.0.offset(i as isize * v.1);
            out.0.offset(start + i as isize * step).write(val);
        }
    }
}

/// Flattens `v` in C-order along the `k`-th diagonal of a square matrix already filled with zeros.
///
/// # Safety
/// `v` must be valid for `shape` and `out` must point to an `(n, n)` matrix where
/// `n = shape.iter().product::<usize>() + k.unsigned_abs()`.
pub unsafe fn diag_flat_raw<T: Copy>(
    shape: &[usize],
    v: (*const T, &[isize]),
    k: isize,
    out: (*mut T, &[isize]),
) {
    let (r0, c0) = if k >= 0 {
        (0, k.unsigned_abs())
    } else {
        (k.unsigned_abs(), 0)
    };
    let (s0, s1) = (out.1[0], out.1[1]);
    let mut dst = unsafe { out.0.offset(r0 as isize * s0 + c0 as isize * s1) };
    let diag_step = s0 + s1;
    let last = shape.last().copied().unwrap_or(1);
    let sv_col = v.1.last().copied().unwrap_or(0);
    walk::lines(shape, [v.1], |_, [ov]| {
        for c in 0..last {
            unsafe {
                dst.write(*v.0.offset(ov + c as isize * sv_col));
                dst = dst.offset(diag_step);
            }
        }
    });
}

/// Computes the Vandermonde matrix of 1-D `x` into `out` (`len x cols`).
///
/// # Safety
/// `x` must be valid for `len` elements with stride `x.1`; `out` must be valid for `(len, cols)`.
pub unsafe fn vander_raw<T: Number>(
    len: usize,
    cols: usize,
    x: (*const T, isize),
    out: (*mut T, &[isize]),
    one: T,
    increasing: bool,
) {
    if cols == 0 {
        return;
    }
    let (s0, s1) = (out.1[0], out.1[1]);
    for i in 0..len {
        let xi = unsafe { *x.0.offset(i as isize * x.1) };
        let row = i as isize * s0;
        let mut acc = one;
        if increasing {
            unsafe { out.0.offset(row).write(acc) };
            for j in 1..cols {
                acc = acc.multiply(xi);
                unsafe { out.0.offset(row + j as isize * s1).write(acc) };
            }
        } else {
            unsafe { out.0.offset(row + (cols - 1) as isize * s1).write(acc) };
            for j in (0..cols - 1).rev() {
                acc = acc.multiply(xi);
                unsafe { out.0.offset(row + j as isize * s1).write(acc) };
            }
        }
    }
}

/// Fills `out` (`len == n`) with `linspace(start, stop, n, endpoint)` in `f64` and returns `step`.
pub fn linspace_f64(start: f64, stop: f64, n: usize, endpoint: bool, out: &mut [f64]) -> f64 {
    let div = if endpoint { n.saturating_sub(1) } else { n } as f64;
    let delta = stop - start;
    if n == 0 {
        return f64::NAN;
    }
    if div > 0.0 {
        let step = delta / div;
        for (i, slot) in out.iter_mut().enumerate() {
            let val = if step == 0.0 {
                (i as f64 / div) * delta + start
            } else {
                i as f64 * step + start
            };
            *slot = val;
        }
        if endpoint && n > 1 {
            out[n - 1] = stop;
        }
        step
    } else {
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = (i as f64) * delta + start;
        }
        if endpoint && n > 1 {
            out[n - 1] = stop;
        }
        f64::NAN
    }
}

/// Fills `out` (`len == n`) with `logspace(start, stop, n, endpoint, base)` in `f64`.
pub fn logspace_f64(start: f64, stop: f64, n: usize, endpoint: bool, base: f64, out: &mut [f64]) {
    linspace_f64(start, stop, n, endpoint, out);
    for slot in out.iter_mut() {
        *slot = base.powf(*slot);
    }
}

/// Fills `out` (`len == n`) with `geomspace(start, stop, n, endpoint)` in `f64`.
pub fn geomspace_f64(
    start: f64,
    stop: f64,
    n: usize,
    endpoint: bool,
    out: &mut [f64],
) -> Result<()> {
    if start == 0.0 || stop == 0.0 {
        return Err(Error::InvalidValue);
    }
    if !start.is_finite() || !stop.is_finite() || start.signum() != stop.signum() {
        return Err(Error::InvalidValue);
    }
    if n == 0 {
        return Ok(());
    }
    let out_sign = start.signum();
    let s = start / out_sign;
    let e = stop / out_sign;
    logspace_f64(s.log10(), e.log10(), n, endpoint, 10.0, out);
    out[0] = s;
    if n > 1 && endpoint {
        out[n - 1] = e;
    }
    for slot in out.iter_mut() {
        *slot *= out_sign;
    }
    Ok(())
}

/// Fills a single plane of `indices(dims)` for coordinate `axis`.
///
/// # Safety
/// `out` must be valid for `dims` with strides `out.1`.
pub unsafe fn indices_raw<T: Copy>(
    dims: &[usize],
    axis: usize,
    out: (*mut T, &[isize]),
    map: impl Fn(usize) -> T,
) {
    let ndim = dims.len();
    let last = dims[ndim - 1];
    let step = out.1[ndim - 1];
    walk::lines(dims, [out.1], |idx, [oo]| {
        if axis == ndim - 1 {
            for c in 0..last {
                unsafe { out.0.offset(oo + c as isize * step).write(map(c)) };
            }
        } else {
            let val = map(idx[axis]);
            for c in 0..last {
                unsafe { out.0.offset(oo + c as isize * step).write(val) };
            }
        }
    });
}

/// Exact number of elements in `tril_indices(n, k, m)` (`upper=false`) or `triu_indices` (`upper=true`).
pub fn tri_indices_count(n: usize, m: usize, k: isize, upper: bool) -> usize {
    let mut count = 0usize;
    for r in 0..n {
        if upper {
            let c_start = (r as i128 + k as i128).clamp(0, m as i128) as usize;
            count += m - c_start;
        } else {
            let c_end = (r as i128 + k as i128 + 1).clamp(0, m as i128) as usize;
            count += c_end;
        }
    }
    count
}

/// Fills `rows` and `cols` with row-major indices of `tril` (`upper=false`) or `triu` (`upper=true`).
///
/// # Safety
/// `rows` and `cols` must have capacity for `tri_indices_count(n, m, k, upper)` elements.
pub unsafe fn tri_indices_fill<T: Copy>(
    n: usize,
    m: usize,
    k: isize,
    upper: bool,
    rows: *mut T,
    cols: *mut T,
    map: impl Fn(usize) -> T,
) {
    let mut pos = 0isize;
    for r in 0..n {
        let rv = map(r);
        let (c_start, c_end) = if upper {
            ((r as i128 + k as i128).clamp(0, m as i128) as usize, m)
        } else {
            (0, (r as i128 + k as i128 + 1).clamp(0, m as i128) as usize)
        };
        for c in c_start..c_end {
            unsafe {
                rows.offset(pos).write(rv);
                cols.offset(pos).write(map(c));
            }
            pos += 1;
        }
    }
}

/// Fills `out` (`len == m`) with the Bartlett window.
pub fn window_bartlett(m: usize, out: &mut [f64]) {
    if m == 0 {
        return;
    }
    if m == 1 {
        out[0] = 1.0;
        return;
    }
    let denom = (m - 1) as f64;
    for (i, slot) in out.iter_mut().enumerate() {
        let n = (1 - m as i128 + 2 * i as i128) as f64;
        *slot = if n <= 0.0 {
            1.0 + n / denom
        } else {
            1.0 - n / denom
        };
    }
}

fn window_cosine(m: usize, a0: f64, a1: f64, a2: f64, out: &mut [f64]) {
    if m == 0 {
        return;
    }
    if m == 1 {
        out[0] = 1.0;
        return;
    }
    let denom = (m - 1) as f64;
    for (i, slot) in out.iter_mut().enumerate() {
        let n = (1 - m as i128 + 2 * i as i128) as f64;
        let x = PI * n / denom;
        *slot = a0 + a1 * x.cos() + if a2 == 0.0 { 0.0 } else { a2 * (2.0 * x).cos() };
    }
}

/// Fills `out` (`len == m`) with the Blackman window.
pub fn window_blackman(m: usize, out: &mut [f64]) {
    window_cosine(m, 0.42, 0.5, 0.08, out);
}

/// Fills `out` (`len == m`) with the Hamming window.
pub fn window_hamming(m: usize, out: &mut [f64]) {
    window_cosine(m, 0.54, 0.46, 0.0, out);
}

/// Fills `out` (`len == m`) with the Hanning (Hann) window.
pub fn window_hanning(m: usize, out: &mut [f64]) {
    window_cosine(m, 0.5, 0.5, 0.0, out);
}

/// Fills `out` (`len == m`) with the Kaiser window.
pub fn window_kaiser(m: usize, beta: f64, out: &mut [f64]) {
    if m == 0 {
        return;
    }
    if m == 1 {
        out[0] = 1.0;
        return;
    }
    let alpha = (m - 1) as f64 / 2.0;
    let denom = <f64 as Float>::i0(beta);
    for (i, slot) in out.iter_mut().enumerate() {
        let ratio = (i as f64 - alpha) / alpha;
        *slot = <f64 as Float>::i0(beta * (1.0 - ratio * ratio).sqrt()) / denom;
    }
}
