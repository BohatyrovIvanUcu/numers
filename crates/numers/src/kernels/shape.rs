//! Parts of arrays, other shapes, and several arrays joined into one.

use std::ops::{Range, RangeFrom, RangeFull, RangeTo};

use crate::kernels::typed::{Array, AsView, View};
use crate::kernels::walk::{self, broadcast_strides};
use crate::{Error, MAX_NDIM, Result};

/// What to take from one axis. Made by [`s!`](crate::s).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Slice {
    /// One position. The axis disappears.
    At(isize),
    /// `start:stop:step` in Python.
    Range {
        start: Option<isize>,
        stop: Option<isize>,
        step: isize,
    },
}

impl From<isize> for Slice {
    fn from(i: isize) -> Self {
        Slice::At(i)
    }
}

macro_rules! ranges {
    ($($range:ty, $r:ident => $start:expr, $stop:expr;)*) => {$(
        impl From<$range> for Slice {
            fn from(r: $range) -> Self {
                Slice::from((r, 1))
            }
        }
        impl From<($range, isize)> for Slice {
            fn from(($r, step): ($range, isize)) -> Self {
                Slice::Range { start: $start, stop: $stop, step }
            }
        }
    )*};
}
ranges! {
    Range<isize>, r => Some(r.start), Some(r.end);
    RangeFrom<isize>, r => Some(r.start), None;
    RangeTo<isize>, r => None, Some(r.end);
    RangeFull, _r => None, None;
}

/// The index of a part of an array, one entry for each axis: a position, a range, or a pair of a
/// range and a step. Negative numbers count from the end, as in NumPy.
///
/// | NumPy | Rust |
/// |---|---|
/// | `a[0]` | `a.slice(s![0])?` |
/// | `a[:, -1]` | `a.slice(s![.., -1])?` |
/// | `a[1:3, ::2]` | `a.slice(s![1..3, (.., 2)])?` |
/// | `a[::-1]` | `a.slice(s![(.., -1)])?` |
macro_rules! s {
    ($($x:expr),* $(,)?) => { &[$(Slice::from($x)),*] as &[Slice] };
}

/// The first position, the number of positions and the step for an axis of length `n`.
fn resolve(slice: Slice, n: usize) -> Result<(isize, usize, isize)> {
    let len = n as isize;
    let from_end = |i: isize| if i < 0 { i + len } else { i };
    match slice {
        Slice::At(i) => match from_end(i) {
            at if (0..len).contains(&at) => Ok((at, 1, 0)),
            _ => Err(Error::IndexOutOfRange { index: i, len: n }),
        },
        Slice::Range { step: 0, .. } => Err(Error::ZeroStep),
        Slice::Range { start, stop, step } => {
            // As in Python: a range may exceed the axis, it is cut off.
            let (low, high) = if step > 0 { (0, len) } else { (-1, len - 1) };
            let (first, last) = if step > 0 { (low, high) } else { (high, low) };
            let start = start.map_or(first, |i| from_end(i).clamp(low, high));
            let stop = stop.map_or(last, |i| from_end(i).clamp(low, high));
            let distance = if step > 0 { stop - start } else { start - stop };
            let count = match distance {
                ..=0 => 0,
                d => (d as usize - 1) / step.unsigned_abs() + 1,
            };
            Ok((start, count, step))
        }
    }
}

impl<'a, T> View<'a, T> {
    /// A part of the array. Axes without an entry in `index` are kept whole. Nothing is copied.
    ///
    /// ```
    /// # use numers::{Array, s};
    /// let a = Array::arange(0, 12, 1)?.reshape(&[3, 4])?;
    /// assert_eq!(a.slice(s![1, 1..3])?.to_array().as_slice(), &[5, 6]);
    /// assert_eq!(a.slice(s![(.., -2), -1])?.to_array().as_slice(), &[11, 3]);
    /// # Ok::<(), numers::Error>(())
    /// ```
    pub fn slice(&self, index: &[Slice]) -> Result<View<'a, T>> {
        let (shape, strides) = (self.shape(), self.layout.strides());
        if index.len() > shape.len() {
            return Err(Error::AxisOutOfRange {
                axis: index.len() - 1,
                ndim: shape.len(),
            });
        }
        let (mut new_shape, mut new_strides) = ([0; MAX_NDIM], [0; MAX_NDIM]);
        let (mut ndim, mut offset) = (0, 0isize);
        for (axis, (&n, &stride)) in shape.iter().zip(strides).enumerate() {
            let all = Slice::from(..);
            let slice = *index.get(axis).unwrap_or(&all);
            let (start, count, step) = resolve(slice, n)?;
            // Wrapping: without elements the numbers mean nothing, with them they are in bounds.
            offset = offset.wrapping_add(start.wrapping_mul(stride));
            if !matches!(slice, Slice::At(_)) {
                (new_shape[ndim], new_strides[ndim]) = (count, stride.wrapping_mul(step));
                ndim += 1;
            }
        }
        // SAFETY: every element of the new view is an element of this one.
        unsafe {
            View::from_raw_parts(
                self.ptr.wrapping_offset(offset),
                &new_shape[..ndim],
                &new_strides[..ndim],
            )
        }
    }

    /// The axes in another order: axis `i` of the result is axis `axes[i]` of this array. Nothing
    /// is copied.
    pub fn permute(&self, axes: &[usize]) -> Result<View<'a, T>> {
        let (shape, strides) = (self.shape(), self.layout.strides());
        let ndim = shape.len();
        let mut seen = [false; MAX_NDIM];
        let (mut new_shape, mut new_strides) = ([0; MAX_NDIM], [0; MAX_NDIM]);
        for (i, &axis) in axes.iter().enumerate() {
            if axis >= ndim {
                return Err(Error::AxisOutOfRange { axis, ndim });
            }
            if std::mem::replace(&mut seen[axis], true) {
                return Err(Error::NotAPermutation);
            }
            (new_shape[i], new_strides[i]) = (shape[axis], strides[axis]);
        }
        if axes.len() != ndim {
            return Err(Error::NotAPermutation);
        }
        // SAFETY: the same elements in another order.
        unsafe { View::from_raw_parts(self.ptr, &new_shape[..ndim], &new_strides[..ndim]) }
    }

    /// The array repeated along new axes and axes of length 1. Nothing is copied.
    pub fn broadcast_to(&self, shape: &[usize]) -> Result<View<'a, T>> {
        if shape.len() > MAX_NDIM {
            return Err(Error::TooManyDims(shape.len()));
        }
        if crate::layout::checked_count(shape).is_none() {
            return Err(Error::LengthMismatch {
                data: 0,
                shape: usize::MAX,
            });
        }
        let strides = broadcast_strides(self.shape(), self.layout.strides(), shape)?;
        // SAFETY: the strides of repeated axes are 0, so only existing elements are read.
        unsafe { View::from_raw_parts(self.ptr, shape, &strides[..shape.len()]) }
    }
}

impl<T> View<'_, T> {
    /// The array with a new axis of length 1.
    pub(crate) fn with_axis(&self, axis: usize) -> Result<Self> {
        let (mut shape, mut strides) = (self.shape().to_vec(), self.layout.strides().to_vec());
        if axis > shape.len() {
            let ndim = shape.len() + 1;
            return Err(Error::AxisOutOfRange { axis, ndim });
        }
        shape.insert(axis, 1);
        strides.insert(axis, 0);
        // SAFETY: an axis of length 1 adds no elements.
        unsafe { View::from_raw_parts(self.ptr, &shape, &strides) }
    }
}

impl<T: Copy> View<'_, T> {
    /// A copy that owns its elements.
    pub fn to_array(&self) -> Array<T> {
        self.map(|x| x)
    }
}

impl<T> Array<T> {
    /// See [`View::slice`].
    pub fn slice(&self, index: &[Slice]) -> Result<View<'_, T>> {
        self.view().slice(index)
    }

    /// The same elements, in row-major order, in another shape. Nothing is copied.
    pub fn reshape(self, shape: &[usize]) -> Result<Self> {
        Array::from_vec(self.into_vec(), shape)
    }
}

impl<T: Copy> Array<T> {
    /// Writes `value` to a part of the array, `a[index] = value` in NumPy. The shape of `value`
    /// broadcasts.
    ///
    /// ```
    /// # use numers::{Array, s};
    /// let mut a = Array::zeros(&[2, 3])?;
    /// a.assign(s![.., 1..], &Array::from_vec(vec![7, 8], &[2])?)?;
    /// assert_eq!(a.as_slice(), &[0, 7, 8, 0, 7, 8]);
    /// # Ok::<(), numers::Error>(())
    /// ```
    pub fn assign(&mut self, index: &[Slice], value: &impl AsView<T>) -> Result<()> {
        let part = self.slice(index)?;
        let value = value.as_view().broadcast_to(part.shape())?;
        let layout = part.layout;
        if value.shape().contains(&0) {
            return Ok(());
        }
        // SAFETY: the part has elements, and they are elements of `self`.
        let offset = unsafe { part.ptr.byte_offset_from(self.as_slice().as_ptr()) };
        // SAFETY: `value` cannot overlap with `self`, which is borrowed mutably.
        unsafe {
            let out = self.as_mut_slice().as_mut_ptr().byte_offset(offset);
            copy(value, out, layout.strides());
        }
        Ok(())
    }
}

/// Copies all elements of `a`.
///
/// # Safety
/// `out` must be valid for writes at every element of the shape of `a` and not overlap with it.
unsafe fn copy<T: Copy>(a: View<T>, out: *mut T, strides: &[isize]) {
    // SAFETY: `a` is a valid view, the caller promises the rest.
    unsafe {
        let from = (a.ptr, a.layout.strides());
        walk::unary(a.shape(), from, (out, strides), |x| x)
    }
}

/// Joins arrays along an existing axis. All other axes must have the same length.
///
/// ```
/// # use numers::{Array, concatenate};
/// let a = Array::from_vec(vec![1, 2, 3, 4], &[2, 2])?;
/// let b = Array::from_vec(vec![5, 6], &[2, 1])?;
/// assert_eq!(concatenate(&[&a, &b], 1)?.as_slice(), &[1, 2, 5, 3, 4, 6]);
/// # Ok::<(), numers::Error>(())
/// ```
pub fn concatenate<T: Copy>(arrays: &[impl AsView<T>], axis: usize) -> Result<Array<T>> {
    let first = arrays.first().ok_or(Error::Empty)?.as_view();
    let ndim = first.shape().len();
    if axis >= ndim {
        return Err(Error::AxisOutOfRange { axis, ndim });
    }
    let mut shape = first.shape().to_vec();
    shape[axis] = 0;
    for a in arrays {
        let a = a.as_view();
        let fits = |i: usize| i == axis || a.shape()[i] == shape[i];
        if a.shape().len() != ndim || !(0..ndim).all(fits) {
            return Err(Error::ShapeMismatch);
        }
        shape[axis] += a.shape()[axis];
    }
    // SAFETY: the parts lie one after another along `axis` and fill the result.
    Ok(unsafe {
        Array::build(&shape, |out: *mut T, strides| {
            let mut at = 0;
            for a in arrays {
                let a = a.as_view();
                copy(a, out.wrapping_offset(at * strides[axis]), strides);
                at += a.shape()[axis] as isize;
            }
        })
    })
}

/// Joins arrays of the same shape along a new axis.
///
/// ```
/// # use numers::{Array, stack};
/// let (a, b) = (Array::arange(0, 3, 1)?, Array::arange(3, 6, 1)?);
/// assert_eq!(stack(&[&a, &b], 0)?.shape(), &[2, 3]);
/// assert_eq!(stack(&[&a, &b], 1)?.as_slice(), &[0, 3, 1, 4, 2, 5]);
/// # Ok::<(), numers::Error>(())
/// ```
pub fn stack<T: Copy>(arrays: &[impl AsView<T>], axis: usize) -> Result<Array<T>> {
    let views = arrays.iter().map(|a| a.as_view().with_axis(axis));
    let views: Vec<_> = views.collect::<Result<_>>()?;
    concatenate(&views, axis)
}

/// Joins arrays vertically (along axis 0; 1-D arrays become `(1, n)`).
pub fn vstack<T: Copy>(arrays: &[impl AsView<T>]) -> Result<Array<T>> {
    if arrays.is_empty() {
        return Err(Error::Empty);
    }
    let views: Vec<View<'_, T>> = arrays
        .iter()
        .map(|a| {
            let v = a.as_view();
            if v.shape().len() == 1 {
                v.with_axis(0)
            } else {
                Ok(v)
            }
        })
        .collect::<Result<_>>()?;
    concatenate(&views, 0)
}

/// Joins arrays horizontally (along axis 1, or axis 0 for 1-D arrays).
pub fn hstack<T: Copy>(arrays: &[impl AsView<T>]) -> Result<Array<T>> {
    let first = arrays.first().ok_or(Error::Empty)?.as_view();
    let axis = usize::from(first.shape().len() > 1);
    concatenate(arrays, axis)
}

/// Joins arrays depth-wise (along axis 2, promoting <3-D arrays).
pub fn dstack<T: Copy>(arrays: &[impl AsView<T>]) -> Result<Array<T>> {
    if arrays.is_empty() {
        return Err(Error::Empty);
    }
    let views: Vec<View<'_, T>> = arrays
        .iter()
        .map(|a| {
            let v = a.as_view();
            match v.shape().len() {
                0 => v.with_axis(0)?.with_axis(1)?.with_axis(2),
                1 => v.with_axis(0)?.with_axis(2),
                2 => v.with_axis(2),
                _ => Ok(v),
            }
        })
        .collect::<Result<_>>()?;
    concatenate(&views, 2)
}

/// Computes the common broadcast shape of several shapes.
///
/// ```
/// # use numers::broadcast_shapes;
/// assert_eq!(broadcast_shapes(&[&[2, 1][..], &[3][..]])?, vec![2, 3]);
/// # Ok::<(), numers::Error>(())
/// ```
pub fn broadcast_shapes(shapes: &[&[usize]]) -> Result<Vec<usize>> {
    let ndim = shapes.iter().map(|s| s.len()).max().unwrap_or(0);
    if ndim > MAX_NDIM {
        return Err(Error::TooManyDims(ndim));
    }
    let mut out = vec![1usize; ndim];
    for &s in shapes {
        let lead = ndim - s.len();
        for (d, &n) in out[lead..].iter_mut().zip(s) {
            if *d == 1 {
                *d = n;
            } else if n != 1 && n != *d {
                return Err(Error::ShapeMismatch);
            }
        }
    }
    Ok(out)
}

impl<'a, T> View<'a, T> {
    /// Swaps two axes without copying.
    pub fn swapaxes(&self, axis1: usize, axis2: usize) -> Result<View<'a, T>> {
        let ndim = self.shape().len();
        if axis1 >= ndim {
            return Err(Error::AxisOutOfRange { axis: axis1, ndim });
        }
        if axis2 >= ndim {
            return Err(Error::AxisOutOfRange { axis: axis2, ndim });
        }
        let mut axes: Vec<usize> = (0..ndim).collect();
        axes.swap(axis1, axis2);
        self.permute(&axes)
    }

    /// Removes all axes of length 1 without copying.
    pub fn squeeze(&self) -> View<'a, T> {
        let (shape, strides) = (self.shape(), self.layout.strides());
        let (mut ns, mut nst, mut n) = ([0; MAX_NDIM], [0; MAX_NDIM], 0);
        for (&d, &s) in shape.iter().zip(strides) {
            if d != 1 {
                ns[n] = d;
                nst[n] = s;
                n += 1;
            }
        }
        // SAFETY: subset of axes, same memory.
        unsafe { View::from_raw_parts(self.ptr, &ns[..n], &nst[..n]) }.expect("ndim <= MAX_NDIM")
    }

    /// Inserts a new axis of length 1 at `axis` without copying.
    pub fn expand_dims(&self, axis: usize) -> Result<View<'a, T>> {
        self.with_axis(axis)
    }

    /// Reverses elements along `axis` without copying.
    pub fn flip(&self, axis: usize) -> Result<View<'a, T>> {
        let (shape, strides) = (self.shape(), self.layout.strides());
        let ndim = shape.len();
        if axis >= ndim {
            return Err(Error::AxisOutOfRange { axis, ndim });
        }
        let mut ns = [0; MAX_NDIM];
        let mut nst = [0; MAX_NDIM];
        ns[..ndim].copy_from_slice(shape);
        nst[..ndim].copy_from_slice(strides);
        let len = ns[axis];
        let mut ptr = self.ptr;
        if len > 1 {
            ptr = ptr.wrapping_offset((len as isize - 1) * nst[axis]);
        }
        nst[axis] = -nst[axis];
        // SAFETY: reversed stride stays inside the exact same elements.
        unsafe { View::from_raw_parts(ptr, &ns[..ndim], &nst[..ndim]) }
    }

    /// Rotates 2-D or N-D array by `k * 90` degrees in the `(axes.0, axes.1)` plane without copying.
    pub fn rot90(&self, k: isize, axes: (usize, usize)) -> Result<View<'a, T>> {
        let ndim = self.shape().len();
        let (a0, a1) = axes;
        if a0 >= ndim {
            return Err(Error::AxisOutOfRange { axis: a0, ndim });
        }
        if a1 >= ndim {
            return Err(Error::AxisOutOfRange { axis: a1, ndim });
        }
        if a0 == a1 {
            return Err(Error::NotAPermutation);
        }
        match k.rem_euclid(4) {
            0 => unsafe { View::from_raw_parts(self.ptr, self.shape(), self.layout.strides()) },
            1 => self.flip(a1)?.swapaxes(a0, a1),
            2 => self.flip(a0)?.flip(a1),
            _ => self.flip(a0)?.swapaxes(a0, a1),
        }
    }
}

impl<'a, T: Copy> View<'a, T> {
    /// Splits the view into `sections` equal parts along `axis`.
    pub fn split(&self, sections: usize, axis: usize) -> Result<Vec<View<'a, T>>> {
        let shape = self.shape();
        if axis >= shape.len() {
            return Err(Error::AxisOutOfRange {
                axis,
                ndim: shape.len(),
            });
        }
        if sections == 0 || !shape[axis].is_multiple_of(sections) {
            return Err(Error::ShapeMismatch);
        }
        let step = shape[axis] / sections;
        let cuts: Vec<usize> = (1..sections).map(|i| i * step).collect();
        self.split_at(&cuts, axis)
    }

    /// Splits the view at explicit indices `indices` along `axis`.
    pub fn split_at(&self, indices: &[usize], axis: usize) -> Result<Vec<View<'a, T>>> {
        let (shape, strides) = (self.shape(), self.layout.strides());
        let ndim = shape.len();
        if axis >= ndim {
            return Err(Error::AxisOutOfRange { axis, ndim });
        }
        let len = shape[axis];
        let mut out = Vec::with_capacity(indices.len() + 1);
        let mut prev = 0isize;
        for &idx in indices {
            let cur = idx.min(len) as isize;
            let count = (cur - prev).max(0) as usize;
            let mut ns = shape.to_vec();
            ns[axis] = count;
            let ptr = if count == 0 {
                self.ptr
            } else {
                self.ptr.wrapping_offset(prev * strides[axis])
            };
            // SAFETY: sub-slice lies inside `self`.
            out.push(unsafe { View::from_raw_parts(ptr, &ns, strides) }?);
            prev = cur;
        }
        let count = (len as isize - prev).max(0) as usize;
        let mut ns = shape.to_vec();
        ns[axis] = count;
        let ptr = if count == 0 {
            self.ptr
        } else {
            self.ptr.wrapping_offset(prev * strides[axis])
        };
        out.push(unsafe { View::from_raw_parts(ptr, &ns, strides) }?);
        Ok(out)
    }
}

impl<T: Copy> View<'_, T> {
    /// Flattened 1-D array in row-major order.
    pub fn ravel(&self) -> Array<T> {
        let shape = self.shape();
        let n: usize = shape.iter().product();
        let mut out: Vec<T> = Vec::with_capacity(n);
        if n > 0 {
            let dst = out.as_mut_ptr().cast::<u8>();
            // SAFETY: `self` is valid for `n` elements; `dst` has capacity `n`.
            unsafe {
                copy_strided_c(
                    shape,
                    self.ptr.cast(),
                    self.layout.strides(),
                    dst,
                    size_of::<T>(),
                );
                out.set_len(n);
            }
        }
        Array::from_vec(out, &[n]).expect("1-D shape fits")
    }
}

impl<T: Copy> Array<T> {
    /// Swaps two axes, returning a view.
    pub fn swapaxes(&self, axis1: usize, axis2: usize) -> Result<View<'_, T>> {
        self.view().swapaxes(axis1, axis2)
    }

    /// Removes all axes of length 1, returning a view.
    pub fn squeeze(&self) -> View<'_, T> {
        self.view().squeeze()
    }

    /// Inserts an axis of length 1 at `axis`, returning a view.
    pub fn expand_dims(&self, axis: usize) -> Result<View<'_, T>> {
        self.view().expand_dims(axis)
    }

    /// Reverses elements along `axis`, returning a view.
    pub fn flip(&self, axis: usize) -> Result<View<'_, T>> {
        self.view().flip(axis)
    }

    /// Rotates by `k * 90` degrees in `(axes.0, axes.1)`, returning a view.
    pub fn rot90(&self, k: isize, axes: (usize, usize)) -> Result<View<'_, T>> {
        self.view().rot90(k, axes)
    }

    /// Flattened 1-D array in row-major order.
    pub fn ravel(&self) -> Array<T> {
        self.view().ravel()
    }

    /// Rolls elements along `axis` by `shift`.
    pub fn roll(&self, shift: isize, axis: usize) -> Result<Array<T>> {
        let shape = self.shape();
        if axis >= shape.len() {
            return Err(Error::AxisOutOfRange {
                axis,
                ndim: shape.len(),
            });
        }
        // SAFETY: `self` is valid; output is fresh memory of the same shape.
        Ok(unsafe {
            Array::build(shape, |out: *mut T, so| {
                roll_raw(
                    shape,
                    axis,
                    shift,
                    (
                        self.as_slice().as_ptr().cast(),
                        self.view().layout.strides(),
                    ),
                    (out.cast(), so),
                    size_of::<T>(),
                );
            })
        })
    }

    /// Repeats each element `repeats` times along `axis`.
    pub fn repeat(&self, repeats: usize, axis: usize) -> Result<Array<T>> {
        let shape = self.shape();
        if axis >= shape.len() {
            return Err(Error::AxisOutOfRange {
                axis,
                ndim: shape.len(),
            });
        }
        let mut out_shape = shape.to_vec();
        out_shape[axis] *= repeats;
        let rep = [repeats];
        // SAFETY: `self` is valid; output is fresh memory of `out_shape`.
        Ok(unsafe {
            Array::build(&out_shape, |out: *mut T, so| {
                repeat_raw(
                    shape,
                    axis,
                    &rep,
                    (
                        self.as_slice().as_ptr().cast(),
                        self.view().layout.strides(),
                    ),
                    (out.cast(), so),
                    size_of::<T>(),
                );
            })
        })
    }

    /// Repeats the array according to `reps`.
    pub fn tile(&self, reps: &[usize]) -> Result<Array<T>> {
        let shape = self.shape();
        let ndim = shape.len().max(reps.len());
        if ndim > MAX_NDIM {
            return Err(Error::TooManyDims(ndim));
        }
        let mut out_shape = vec![1usize; ndim];
        let a_lead = ndim - shape.len();
        let r_lead = ndim - reps.len();
        for (i, &d) in shape.iter().enumerate() {
            out_shape[a_lead + i] *= d;
        }
        for (i, &r) in reps.iter().enumerate() {
            out_shape[r_lead + i] *= r;
        }
        // SAFETY: `self` is valid; output is fresh memory of `out_shape`.
        Ok(unsafe {
            Array::build(&out_shape, |out: *mut T, so| {
                tile_raw(
                    shape,
                    (
                        self.as_slice().as_ptr().cast(),
                        self.view().layout.strides(),
                    ),
                    &out_shape,
                    (out.cast(), so),
                    size_of::<T>(),
                );
            })
        })
    }
}

/// Copies elements of `src` (with element `strides`) into contiguous C-order buffer `dst`.
///
/// # Safety
/// `src` must be valid for `shape` and `strides`; `dst` must hold `shape.iter().product() * elem_size` bytes.
pub unsafe fn copy_strided_c(
    shape: &[usize],
    src: *const u8,
    strides: &[isize],
    mut dst: *mut u8,
    elem_size: usize,
) {
    if shape.contains(&0) {
        return;
    }
    if shape.is_empty() {
        unsafe { dst.copy_from_nonoverlapping(src, elem_size) };
        return;
    }
    let last = shape[shape.len() - 1];
    let step = strides[shape.len() - 1] * elem_size as isize;
    walk::lines(shape, [strides], |_, [off]| unsafe {
        let row = src.offset(off * elem_size as isize);
        if step == elem_size as isize {
            let bytes = last * elem_size;
            dst.copy_from_nonoverlapping(row, bytes);
            dst = dst.add(bytes);
        } else {
            for i in 0..last as isize {
                dst.copy_from_nonoverlapping(row.offset(i * step), elem_size);
                dst = dst.add(elem_size);
            }
        }
    });
}

/// Copies elements of `src` into contiguous Fortran-order buffer `dst`.
///
/// # Safety
/// As for [`copy_strided_c`].
pub unsafe fn copy_strided_f(
    shape: &[usize],
    src: *const u8,
    strides: &[isize],
    dst: *mut u8,
    elem_size: usize,
) {
    if shape.contains(&0) {
        return;
    }
    let ndim = shape.len();
    let mut rev_shape = shape.to_vec();
    rev_shape.reverse();
    let mut rev_strides = strides[..ndim].to_vec();
    rev_strides.reverse();
    unsafe { copy_strided_c(&rev_shape, src, &rev_strides, dst, elem_size) };
}

/// Copies `src` (`shape`) into `dst` (`shape`) with arbitrary byte-element strides.
///
/// # Safety
/// `src` and `dst` must be valid for `shape` with element strides and not overlap.
pub unsafe fn copy_strided_to(
    shape: &[usize],
    src: (*const u8, &[isize]),
    dst: (*mut u8, &[isize]),
    elem_size: usize,
) {
    if shape.contains(&0) {
        return;
    }
    if shape.is_empty() {
        unsafe { dst.0.copy_from_nonoverlapping(src.0, elem_size) };
        return;
    }
    let es = elem_size as isize;
    walk::walk(shape, [dst.1, src.1], |at, len, step| unsafe {
        let (d0, s0) = (dst.0.offset(at[0] * es), src.0.offset(at[1] * es));
        if step == [1, 1] {
            d0.copy_from_nonoverlapping(s0, len * elem_size);
        } else {
            let (sd, ss) = (step[0] * es, step[1] * es);
            for i in 0..len as isize {
                d0.offset(i * sd)
                    .copy_from_nonoverlapping(s0.offset(i * ss), elem_size);
            }
        }
    });
}

/// Shifts elements along `axis` by `shift` positions.
///
/// # Safety
/// `src` and `dst` must be valid for `shape` and not overlap.
pub unsafe fn roll_raw(
    shape: &[usize],
    axis: usize,
    shift: isize,
    src: (*const u8, &[isize]),
    dst: (*mut u8, &[isize]),
    elem_size: usize,
) {
    let n = shape[axis];
    if n == 0 || shape.contains(&0) {
        return;
    }
    let sh = shift.rem_euclid(n as isize) as usize;
    let es = elem_size as isize;
    let (sa, sd) = (src.1[axis] * es, dst.1[axis] * es);
    let mut outer = [1usize; MAX_NDIM];
    outer[..shape.len()].copy_from_slice(shape);
    outer[axis] = 1;
    walk::walk(
        &outer[..shape.len()],
        [dst.1, src.1],
        |at, len, step| unsafe {
            for i in 0..len as isize {
                let sp = src.0.offset((at[1] + i * step[1]) * es);
                let dp = dst.0.offset((at[0] + i * step[0]) * es);
                for j in 0..n {
                    let to = (j + sh) % n;
                    dp.offset(to as isize * sd)
                        .copy_from_nonoverlapping(sp.offset(j as isize * sa), elem_size);
                }
            }
        },
    );
}

/// Repeats elements along `axis` according to `repeats` (length 1 or `shape[axis]`).
///
/// # Safety
/// `src` must be valid for `shape` and `dst` for `shape` with `axis` scaled by sum of `repeats`.
pub unsafe fn repeat_raw(
    shape: &[usize],
    axis: usize,
    repeats: &[usize],
    src: (*const u8, &[isize]),
    dst: (*mut u8, &[isize]),
    elem_size: usize,
) {
    let n = shape[axis];
    if n == 0 || shape.contains(&0) {
        return;
    }
    let es = elem_size as isize;
    let (sa, sd) = (src.1[axis] * es, dst.1[axis] * es);
    let mut outer = [1usize; MAX_NDIM];
    outer[..shape.len()].copy_from_slice(shape);
    outer[axis] = 1;
    walk::walk(
        &outer[..shape.len()],
        [dst.1, src.1],
        |at, len, step| unsafe {
            for i in 0..len as isize {
                let sp = src.0.offset((at[1] + i * step[1]) * es);
                let dp = dst.0.offset((at[0] + i * step[0]) * es);
                let mut out_j = 0isize;
                for j in 0..n {
                    let r = if repeats.len() == 1 {
                        repeats[0]
                    } else {
                        repeats[j]
                    };
                    let src_elem = sp.offset(j as isize * sa);
                    for _ in 0..r {
                        dp.offset(out_j * sd)
                            .copy_from_nonoverlapping(src_elem, elem_size);
                        out_j += 1;
                    }
                }
            }
        },
    );
}

/// Tiles `src` (`src_shape`) into `dst` (`dst_shape`).
///
/// # Safety
/// `src` and `dst` must be valid for `src_shape` and `dst_shape`.
pub unsafe fn tile_raw(
    src_shape: &[usize],
    src: (*const u8, &[isize]),
    dst_shape: &[usize],
    dst: (*mut u8, &[isize]),
    elem_size: usize,
) {
    if dst_shape.contains(&0) {
        return;
    }
    let ndim = dst_shape.len();
    let lead = ndim - src_shape.len();
    let mut pad_shape = [1usize; MAX_NDIM];
    let mut pad_strides = [0isize; MAX_NDIM];
    pad_shape[lead..ndim].copy_from_slice(src_shape);
    pad_strides[lead..ndim].copy_from_slice(src.1);
    let es = elem_size as isize;
    let last = dst_shape[ndim - 1];
    let last_src = pad_shape[ndim - 1];
    let sd_last = dst.1[ndim - 1] * es;
    let ss_last = pad_strides[ndim - 1] * es;
    walk::lines(dst_shape, [dst.1], |idx, [od]| unsafe {
        let mut os = 0isize;
        for ax in 0..ndim - 1 {
            os += (idx[ax] % pad_shape[ax]) as isize * pad_strides[ax];
        }
        let sp = src.0.offset(os * es);
        let dp = dst.0.offset(od * es);
        for c in 0..last {
            dp.offset(c as isize * sd_last)
                .copy_from_nonoverlapping(sp.offset((c % last_src) as isize * ss_last), elem_size);
        }
    });
}
