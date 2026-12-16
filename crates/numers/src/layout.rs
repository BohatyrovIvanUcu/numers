//! Hybrid inline/heap shapes, strides, and layout helpers (stack inline up to 8D, heap up to 64D).

use std::ops::{Deref, DerefMut};

use crate::error::{Error, Result};

/// Dimensions up to this count live inline on the stack without heap allocation.
pub const INLINE_NDIM: usize = 8;

/// Maximum supported array rank, matching NumPy's `NPY_MAXDIMS`.
pub const MAX_NDIM: usize = 64;

/// Memory layout order for new allocations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Order {
    /// Row-major: the last axis is contiguous.
    C,
    /// Column-major: the first axis is contiguous.
    F,
}

/// Memory layout order accepted by copy and conversion APIs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CopyOrder {
    /// Row-major.
    C,
    /// Column-major.
    F,
    /// Column-major if input is F-contiguous and not C-contiguous, else row-major.
    A,
    /// Preserve the memory axis order of the input as closely as possible.
    K,
}

/// Hybrid vector over up to [`MAX_NDIM`] elements: inline on stack up to [`INLINE_NDIM`], heap above.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SmallAxis<T: Copy + Default> {
    Inline { len: u8, data: [T; INLINE_NDIM] },
    Heap(Box<[T]>),
}

pub type Dims = SmallAxis<usize>;
pub type Strides = SmallAxis<isize>;

impl<T: Copy + Default> Default for SmallAxis<T> {
    fn default() -> Self {
        SmallAxis::Inline {
            len: 0,
            data: [T::default(); INLINE_NDIM],
        }
    }
}

impl<T: Copy + Default> SmallAxis<T> {
    pub fn empty() -> Self {
        Self::default()
    }

    pub fn try_from_slice(slice: &[T]) -> Result<Self> {
        if slice.len() > MAX_NDIM {
            return Err(Error::TooManyDims(slice.len()));
        }
        if slice.len() <= INLINE_NDIM {
            let mut data = [T::default(); INLINE_NDIM];
            data[..slice.len()].copy_from_slice(slice);
            Ok(SmallAxis::Inline {
                len: slice.len() as u8,
                data,
            })
        } else {
            Ok(SmallAxis::Heap(slice.to_vec().into_boxed_slice()))
        }
    }

    pub fn filled(len: usize, value: T) -> Result<Self> {
        if len > MAX_NDIM {
            return Err(Error::TooManyDims(len));
        }
        if len <= INLINE_NDIM {
            let mut data = [T::default(); INLINE_NDIM];
            data[..len].fill(value);
            Ok(SmallAxis::Inline {
                len: len as u8,
                data,
            })
        } else {
            Ok(SmallAxis::Heap(vec![value; len].into_boxed_slice()))
        }
    }

    pub fn as_slice(&self) -> &[T] {
        match self {
            SmallAxis::Inline { len, data } => &data[..*len as usize],
            SmallAxis::Heap(slice) => slice,
        }
    }

    pub fn as_mut_slice(&mut self) -> &mut [T] {
        match self {
            SmallAxis::Inline { len, data } => &mut data[..*len as usize],
            SmallAxis::Heap(slice) => slice,
        }
    }

    pub fn is_inline(&self) -> bool {
        matches!(self, SmallAxis::Inline { .. })
    }

    /// Copies into a fixed `MAX_NDIM` stack buffer (for inner kernel plans).
    pub(crate) fn to_buf(&self, pad: T) -> [T; MAX_NDIM] {
        let mut buf = [pad; MAX_NDIM];
        let s = self.as_slice();
        buf[..s.len()].copy_from_slice(s);
        buf
    }
}

impl<T: Copy + Default> Deref for SmallAxis<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        self.as_slice()
    }
}

impl<T: Copy + Default> DerefMut for SmallAxis<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        self.as_mut_slice()
    }
}

impl<T: Copy + Default> AsRef<[T]> for SmallAxis<T> {
    fn as_ref(&self) -> &[T] {
        self.as_slice()
    }
}

/// Checked shape + byte strides of an array.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Layout {
    shape: Dims,
    strides: Strides,
}

impl Layout {
    pub fn new(shape: &[usize], strides: &[isize]) -> Result<Self> {
        if shape.len() != strides.len() {
            return Err(Error::ShapeMismatch);
        }
        Ok(Layout {
            shape: Dims::try_from_slice(shape)?,
            strides: Strides::try_from_slice(strides)?,
        })
    }

    pub fn contiguous(shape: &[usize], itemsize: usize, order: Order) -> Result<Self> {
        let dims = Dims::try_from_slice(shape)?;
        let strides = contiguous_strides(&dims, itemsize, order)?;
        Ok(Layout {
            shape: dims,
            strides,
        })
    }

    pub fn ndim(&self) -> usize {
        self.shape.len()
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn strides(&self) -> &[isize] {
        &self.strides
    }

    pub fn len(&self) -> usize {
        self.shape.iter().product()
    }

    pub fn is_empty(&self) -> bool {
        self.shape.contains(&0)
    }

    pub fn is_c_contiguous(&self, itemsize: usize) -> bool {
        is_contiguous(&self.shape, &self.strides, itemsize, Order::C)
    }

    pub fn is_f_contiguous(&self, itemsize: usize) -> bool {
        is_contiguous(&self.shape, &self.strides, itemsize, Order::F)
    }

    /// Strides measured in elements (exact when byte strides divide by `itemsize.max(1)`).
    pub fn element_strides(&self, itemsize: usize) -> Strides {
        let step = itemsize.max(1) as isize;
        let mut out = self.strides.clone();
        for s in out.iter_mut() {
            *s /= step;
        }
        out
    }

    /// Byte offset of `index`, validating rank and bounds.
    pub fn offset_of(&self, index: &[usize]) -> Result<isize> {
        if index.len() != self.ndim() {
            return Err(Error::ShapeMismatch);
        }
        let mut off = 0isize;
        for ((&i, &n), &s) in index.iter().zip(self.shape()).zip(self.strides()) {
            if i >= n {
                return Err(Error::IndexOutOfRange {
                    index: i as isize,
                    len: n,
                });
            }
            off = off
                .checked_add((i as isize).checked_mul(s).ok_or(Error::Overflow)?)
                .ok_or(Error::Overflow)?;
        }
        Ok(off)
    }
}

/// Number of elements in `shape`, or `None` if the product overflows `usize`.
pub fn checked_count(shape: &[usize]) -> Option<usize> {
    shape.iter().try_fold(1usize, |n, &d| n.checked_mul(d))
}

/// Byte strides of a contiguous array of `shape` and `itemsize` laid out in `order`.
pub fn contiguous_strides(shape: &[usize], itemsize: usize, order: Order) -> Result<Strides> {
    let mut strides = Strides::filled(shape.len(), 0)?;
    if shape.contains(&0) {
        return Ok(strides); // NumPy 2 assigns zero strides to empty arrays
    }
    let mut step = itemsize as isize;
    let mut set = |i: usize| {
        strides[i] = step;
        step = step.saturating_mul(shape[i].max(1) as isize);
    };
    match order {
        Order::C => (0..shape.len()).rev().for_each(&mut set),
        Order::F => (0..shape.len()).for_each(&mut set),
    }
    Ok(strides)
}

/// Whether `shape` + `strides` is contiguous in `order`: axes of length 1 accept any stride,
/// and empty arrays are both C- and F-contiguous.
pub fn is_contiguous(shape: &[usize], strides: &[isize], itemsize: usize, order: Order) -> bool {
    if shape.contains(&0) {
        return true;
    }
    let mut step = itemsize as isize;
    let mut ok = |i: usize| {
        let fits = shape[i] == 1 || strides[i] == step;
        step *= shape[i] as isize;
        fits
    };
    match order {
        Order::C => (0..shape.len()).rev().all(&mut ok),
        Order::F => (0..shape.len()).all(&mut ok),
    }
}

/// Broadcasted shape of `a` and `b`.
pub fn broadcast_shapes(a: &[usize], b: &[usize]) -> Result<Dims> {
    let ndim = a.len().max(b.len());
    let mut shape = Dims::filled(ndim, 1)?;
    for s in [a, b] {
        let lead = ndim - s.len();
        for (d, &n) in shape[lead..].iter_mut().zip(s) {
            if *d == 1 {
                *d = n;
            } else if n != 1 && n != *d {
                return Err(Error::ShapeMismatch);
            }
        }
    }
    Ok(shape)
}

/// Broadcasted shape of all shapes in `shapes` (`Dims::empty()` when `shapes` is empty).
pub fn broadcast_many(shapes: &[&[usize]]) -> Result<Dims> {
    let Some((first, rest)) = shapes.split_first() else {
        return Ok(Dims::empty());
    };
    let mut acc = Dims::try_from_slice(first)?;
    for &s in rest {
        acc = broadcast_shapes(&acc, s)?;
    }
    Ok(acc)
}

/// Resolves a possibly negative axis index into `0..ndim`.
pub fn resolve_axis(axis: isize, ndim: usize) -> Result<usize> {
    if ndim == 0 {
        return Err(Error::AxisOutOfRange {
            axis: axis.unsigned_abs(),
            ndim,
        });
    }
    if axis >= 0 {
        let idx = axis as usize;
        if idx < ndim {
            Ok(idx)
        } else {
            Err(Error::AxisOutOfRange { axis: idx, ndim })
        }
    } else {
        let mag = axis.unsigned_abs();
        if mag <= ndim {
            Ok(ndim - mag)
        } else {
            Err(Error::AxisOutOfRange { axis: mag, ndim })
        }
    }
}

/// Resolves each axis in `axes` against `ndim`, rejecting duplicates.
pub fn normalize_axes(axes: &[isize], ndim: usize) -> Result<Dims> {
    if ndim > MAX_NDIM {
        return Err(Error::TooManyDims(ndim));
    }
    if axes.len() > MAX_NDIM {
        return Err(Error::InvalidValue);
    }
    let mut out = Dims::filled(axes.len(), 0)?;
    let mut seen = [false; MAX_NDIM];
    for (dst, &ax) in out.iter_mut().zip(axes) {
        let idx = resolve_axis(ax, ndim)?;
        if std::mem::replace(&mut seen[idx], true) {
            return Err(Error::InvalidValue);
        }
        *dst = idx;
    }
    Ok(out)
}

/// Strides walking an array of `from`/`strides` as if its shape were `to`.
pub fn broadcast_strides(from: &[usize], strides: &[isize], to: &[usize]) -> Result<Strides> {
    let lead = to
        .len()
        .checked_sub(from.len())
        .ok_or(Error::ShapeMismatch)?;
    let mut out = Strides::filled(to.len(), 0)?;
    for i in 0..from.len() {
        if from[i] == 1 {
            continue;
        }
        if from[i] != to[lead + i] {
            return Err(Error::ShapeMismatch);
        }
        out[lead + i] = strides[i];
    }
    Ok(out)
}

/// Axes from outermost to innermost in memory-friendly ("K") traversal order.
pub fn axis_order(ndim: usize, strides: &[&[isize]]) -> Result<Dims> {
    if ndim > MAX_NDIM {
        return Err(Error::TooManyDims(ndim));
    }
    let mut order = Dims::filled(ndim, 0)?;
    for (i, axis) in order.iter_mut().enumerate() {
        *axis = ndim - 1 - i;
    }
    for i in 1..ndim {
        let axis = order[i];
        let mut pos = i;
        for j in (0..i).rev() {
            let inner = order[j];
            let mut swap = None;
            for s in strides {
                let (x, y) = (s[axis].unsigned_abs(), s[inner].unsigned_abs());
                if x != 0 && y != 0 {
                    if y <= x {
                        swap = Some(false);
                    } else if swap.is_none() {
                        swap = Some(true);
                    }
                }
            }
            match swap {
                Some(true) => pos = j,
                Some(false) => break,
                None => {}
            }
        }
        order[pos..=i].rotate_right(1);
    }
    order.reverse();
    Ok(order)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inline_up_to_8d_heap_up_to_64d() {
        let d8 = Dims::try_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
        assert!(d8.is_inline());
        let d9 = Dims::try_from_slice(&[2; 9]).unwrap();
        assert!(!d9.is_inline());
        assert_eq!(d9.len(), 9);
        let d64 = Dims::try_from_slice(&[1; MAX_NDIM]).unwrap();
        assert_eq!(d64.len(), 64);
        assert_eq!(
            Dims::try_from_slice(&[1; MAX_NDIM + 1]).unwrap_err(),
            Error::TooManyDims(65)
        );
    }

    #[test]
    fn high_dimensional_broadcast_and_strides() {
        let a = [1, 3, 1, 2, 1, 4, 1, 5, 1, 2]; // 10D
        let b = [7, 1, 2, 1, 6, 1, 8, 1, 3, 2]; // 10D
        let joined = broadcast_shapes(&a, &b).unwrap();
        assert_eq!(&*joined, &[7, 3, 2, 2, 6, 4, 8, 5, 3, 2]);

        let sa = contiguous_strides(&a, 8, Order::C).unwrap();
        let ba = broadcast_strides(&a, &sa, &joined).unwrap();
        assert_eq!(ba[0], 0);
        assert_eq!(ba[9], 8);
        assert!(is_contiguous(&a, &sa, 8, Order::C));

        let order = axis_order(10, &[&sa]).unwrap();
        assert_eq!(&*order, &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
    }

    #[test]
    fn axis_and_broadcast_many_helpers() {
        assert_eq!(resolve_axis(0, 3).unwrap(), 0);
        assert_eq!(resolve_axis(-1, 3).unwrap(), 2);
        assert_eq!(resolve_axis(-3, 3).unwrap(), 0);
        assert!(resolve_axis(3, 3).is_err());
        assert!(resolve_axis(-4, 3).is_err());
        assert!(resolve_axis(0, 0).is_err());
        assert_eq!(resolve_axis(-1, 64).unwrap(), 63);

        assert_eq!(&*normalize_axes(&[-1, 0, -2], 4).unwrap(), &[3, 0, 2]);
        assert_eq!(
            normalize_axes(&[1, -3], 4).unwrap_err(),
            Error::InvalidValue
        );

        assert_eq!(&*broadcast_many(&[]).unwrap(), &[]);
        assert_eq!(
            &*broadcast_many(&[&[2, 1, 3], &[1, 4, 1], &[5, 2, 4, 3]]).unwrap(),
            &[5, 2, 4, 3]
        );
        assert_eq!(
            broadcast_many(&[&[2, 3], &[2, 4]]).unwrap_err(),
            Error::ShapeMismatch
        );
    }
}
