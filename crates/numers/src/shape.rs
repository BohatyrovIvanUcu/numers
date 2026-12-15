//! Parts of arrays, other shapes, and several arrays joined into one.

use std::ops::{Range, RangeFrom, RangeFull, RangeTo};

use crate::walk::{self, broadcast_strides};
use crate::{Array, AsView, Error, MAX_NDIM, Result, View};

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
#[macro_export]
macro_rules! s {
    ($($x:expr),* $(,)?) => { &[$($crate::Slice::from($x)),*] as &[$crate::Slice] };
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
        if crate::array::count(shape).is_none() {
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
    pub(crate) fn with_axis(self, axis: usize) -> Result<Self> {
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
