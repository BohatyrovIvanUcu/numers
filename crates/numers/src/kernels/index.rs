//! Picking elements by their position or by a condition, and counting them.

use crate::kernels::element::{Cast, RawBool};
use crate::kernels::typed::{Array, AsView, View};
use crate::kernels::walk::{axis_order, lines, unary};
use crate::{Element, Error, Float, MAX_NDIM, Number, Reduce, Result};

/// The elements of one block: what remains of an array at a fixed position on some axes.
struct Block<'a> {
    shape: &'a [usize],
    strides: &'a [isize],
    /// In row-major order.
    out: [isize; MAX_NDIM],
    size: usize,
    contiguous: bool,
}

impl<'a> Block<'a> {
    fn new(shape: &'a [usize], strides: &'a [isize]) -> Self {
        let (mut out, mut size) = ([0; MAX_NDIM], 1);
        for i in (0..shape.len()).rev() {
            out[i] = size as isize;
            size *= shape[i];
        }
        let contiguous = (0..shape.len()).all(|i| shape[i] == 1 || strides[i] == out[i]);
        Block {
            shape,
            strides,
            out,
            size,
            contiguous,
        }
    }

    unsafe fn copy<T: Copy>(&self, from: *const T, to: *mut T) {
        unsafe {
            if self.contiguous {
                to.copy_from_nonoverlapping(from, self.size);
            } else {
                let out = &self.out[..self.shape.len()];
                unary(self.shape, (from, self.strides), (to, out), |x| x);
            }
        }
    }
}

/// Writes the blocks at the positions `at` of `axis` to `out`, in row-major order.
///
/// # Safety
/// `a` must be valid for reads, `out` for writes of all the elements without overlapping `a`.
/// All positions must be smaller than the length of the axis.
pub unsafe fn take<T: Copy>(
    shape: &[usize],
    axis: usize,
    a: (*const T, &[isize]),
    at: &[usize],
    mut out: *mut T,
) {
    let block = Block::new(&shape[axis + 1..], &a.1[axis + 1..]);
    if block.size == 0 {
        return;
    }
    let step = a.1[axis];
    let mut outer = [1; MAX_NDIM];
    outer[..axis].copy_from_slice(&shape[..axis]);
    lines(&outer[..=axis], [&a.1[..=axis]], |_, [start]| unsafe {
        let a = a.0.offset(start);
        if block.size == 1 {
            for (i, &at) in at.iter().enumerate() {
                out.add(i).write(*a.offset(at as isize * step));
            }
            out = out.add(at.len());
            return;
        }
        for &at in at {
            block.copy(a.offset(at as isize * step), out);
            out = out.add(block.size);
        }
    });
}

/// Writes the blocks where `mask`, which covers the first axes, is true to `out`. There must be
/// `count` of them.
///
/// # Safety
/// As for [`take`], and `mask` must be valid for reads.
pub unsafe fn compress<T: Copy>(
    shape: &[usize],
    a: (*const T, &[isize]),
    mask: (*const RawBool, &[isize]),
    count: usize,
    out: *mut T,
) {
    let (covered, rest) = shape.split_at(mask.1.len());
    let block = Block::new(rest, &a.1[covered.len()..]);
    let (Some(&n), Some(&sm)) = (covered.last(), mask.1.last()) else {
        return;
    };
    let sa = a.1[covered.len() - 1];
    let mut found = 0;
    lines(covered, [&a.1[..covered.len()], mask.1], |_, at| unsafe {
        let (a, mask) = (a.0.offset(at[0]), mask.0.offset(at[1]));
        for i in 0..n as isize {
            if found == count {
                return;
            }
            let (from, hit) = (a.offset(i * sa), bool::from(*mask.offset(i * sm)));
            if block.size == 1 {
                // Without a branch on `hit`, which nobody can predict.
                out.add(found).write(*from);
            } else if hit {
                block.copy(from, out.add(found * block.size));
            }
            found += hit as usize;
        }
    });
}

/// Writes the positions of the elements that are not zero, one column for each axis. There must be
/// `count` of them.
///
/// # Safety
/// `a` must be valid for reads, every column for `count` writes.
pub unsafe fn nonzero<T: Element>(
    shape: &[usize],
    a: (*const T, &[isize]),
    count: usize,
    columns: &[*mut usize],
) {
    let (Some(&n), Some(&step), Some((&last, outer))) =
        (shape.last(), a.1.last(), columns.split_last())
    else {
        return;
    };
    let mut found = 0;
    lines(shape, [a.1], |index, [start]| unsafe {
        let (a, first) = (a.0.offset(start), found);
        for i in 0..n {
            if found == count {
                break;
            }
            last.add(found).write(i);
            found += (*a.offset(i as isize * step)).truthy() as usize;
        }
        for (column, &i) in outer.iter().zip(index) {
            for at in first..found {
                column.add(at).write(i);
            }
        }
    });
}

/// Counts in which of the bins between the `edges`, which are evenly spaced, the elements lie.
///
/// # Safety
/// `a` must be valid for reads. There must be one more edge than `counts`, and at least two.
pub unsafe fn histogram<T: Reduce>(
    shape: &[usize],
    a: (*const T, &[isize]),
    edges: &[T::Mean],
    counts: &mut [usize],
) {
    let n = counts.len();
    let (low, high) = (edges[0], edges[n]);
    let width = high.subtract(low);
    let bins = T::Mean::from_f64(n as f64);
    let order = axis_order(shape.len(), &[a.1]);
    let (mut s, mut steps) = ([1; MAX_NDIM], [0; MAX_NDIM]);
    for (i, &axis) in order[..shape.len()].iter().enumerate() {
        (s[i], steps[i]) = (shape[axis], a.1[axis]);
    }
    let (len, step) = match shape.len() {
        0 => (1, 0),
        ndim => (s[ndim - 1] as isize, steps[ndim - 1]),
    };
    lines(&s[..shape.len()], [&steps[..shape.len()]], |_, [start]| {
        for i in 0..len {
            // SAFETY: promised by the caller.
            let x: T::Mean = unsafe { *a.0.offset(start + i * step) }.cast();
            if !(x >= low && x <= high) {
                continue;
            }
            // NumPy's steps, with the same rounding.
            let guess: f64 = x.subtract(low).divide(width).multiply(bins).cast();
            let mut bin = (guess as usize).min(n - 1);
            if x < edges[bin] {
                bin -= 1;
            }
            if x >= edges[bin + 1] && bin != n - 1 {
                bin += 1;
            }
            counts[bin] += 1;
        }
    });
}

/// How often each of the numbers from 0 to the largest one occurs, and at least `min_length` counts.
///
/// ```
/// # use numers::{Array, bincount};
/// let a = Array::from_vec(vec![1, 3, 1], &[3])?;
/// assert_eq!(bincount(&a, 0).as_slice(), &[0, 2, 0, 1]);
/// # Ok::<(), numers::Error>(())
/// ```
pub fn bincount(a: &impl AsView<usize>, min_length: usize) -> Array<usize> {
    let a = a.as_view().to_array();
    let longest = a.as_slice().iter().max().map_or(0, |&max| max + 1);
    let mut counts = vec![0; longest.max(min_length)];
    for &x in a.as_slice() {
        counts[x] += 1;
    }
    row(counts)
}

pub(crate) fn row<T>(data: Vec<T>) -> Array<T> {
    let n = data.len();
    Array::from_vec(data, &[n]).expect("one axis")
}

macro_rules! picking {
    ($($(#[$doc:meta])* fn $name:ident($self:ident $(, $arg:ident: $ty:ty)*) -> $out:ty $body:block)*) => {
        impl<T: Reduce> View<'_, T> {$(
            $(#[$doc])*
            pub fn $name(&$self $(, $arg: $ty)*) -> $out $body
        )*}
        impl<T: Reduce> Array<T> {$(
            $(#[$doc])*
            pub fn $name(&self $(, $arg: $ty)*) -> $out {
                self.view().$name($($arg),*)
            }
        )*}
    };
}

picking! {
    /// How many elements are not zero.
    fn count_nonzero(self) -> usize {
        self.to_array().as_slice().iter().filter(|x| x.truthy()).count()
    }
    /// The positions of the elements that are not zero, one array for each axis.
    ///
    /// ```
    /// # use numers::Array;
    /// let a = Array::from_vec(vec![0, 5, 7, 0], &[2, 2])?;
    /// let at = a.nonzero();
    /// assert_eq!((at[0].as_slice(), at[1].as_slice()), (&[0, 1][..], &[1, 0][..]));
    /// # Ok::<(), numers::Error>(())
    /// ```
    fn nonzero(self) -> Vec<Array<usize>> {
        let count = self.count_nonzero();
        let mut columns = vec![vec![0; count]; self.shape().len()];
        let pointers: Vec<_> = columns.iter_mut().map(|c| c.as_mut_ptr()).collect();
        // SAFETY: a valid view, and the columns have the length.
        unsafe { nonzero(self.shape(), (self.ptr, self.layout.strides()), count, &pointers) };
        columns.into_iter().map(row).collect()
    }
    /// The elements at these positions of an axis. They may repeat.
    ///
    /// ```
    /// # use numers::Array;
    /// let a = Array::from_vec(vec![1, 2, 3, 4, 5, 6], &[2, 3])?;
    /// assert_eq!(a.take(&[2, 0, 2], 1)?.as_slice(), &[3, 1, 3, 6, 4, 6]);
    /// # Ok::<(), numers::Error>(())
    /// ```
    fn take(self, at: &[usize], axis: usize) -> Result<Array<T>> {
        self.check_axis(axis)?;
        let len = self.shape()[axis];
        if let Some(&index) = at.iter().find(|&&i| i >= len) {
            return Err(Error::IndexOutOfRange { index: index as isize, len });
        }
        let mut shape = self.shape().to_vec();
        shape[axis] = at.len();
        let a = (self.ptr, self.layout.strides());
        // SAFETY: a valid view and fresh memory, the positions are checked.
        Ok(unsafe { Array::build(&shape, |out, _| take(self.shape(), axis, a, at, out)) })
    }
    /// The elements where `mask` is true. If the mask has fewer axes, it picks whole blocks.
    ///
    /// ```
    /// # use numers::{Array, greater};
    /// let a = Array::from_vec(vec![1, 2, 3, 4], &[2, 2])?;
    /// let large = greater(&a, &Array::full(&[], 2)?)?;
    /// assert_eq!(a.select(&large)?.as_slice(), &[3, 4]);
    /// # Ok::<(), numers::Error>(())
    /// ```
    fn select(self, mask: &impl AsView<bool>) -> Result<Array<T>> {
        let mask = mask.as_view();
        let covered = mask.shape().len();
        if covered == 0 || self.shape().get(..covered) != Some(mask.shape()) {
            return Err(Error::ShapeMismatch);
        }
        let count = mask.count_nonzero();
        let mut shape = vec![count];
        shape.extend(&self.shape()[covered..]);
        let a = (self.ptr, self.layout.strides());
        let mask = (mask.ptr.cast(), mask.layout.strides());
        // SAFETY: valid views of the same shape and fresh memory. A `bool` is a valid `RawBool`.
        Ok(unsafe { Array::build(&shape, |out, _| compress(self.shape(), a, mask, count, out)) })
    }
    /// Counts in which of `bins` evenly spaced bins between `low` and `high` the elements lie.
    /// Returns the counts and the edges of the bins. The last bin includes `high`.
    ///
    /// ```
    /// # use numers::Array;
    /// let a = Array::from_vec(vec![1, 2, 2, 5], &[4])?;
    /// let (counts, edges) = a.histogram(2, 1.0, 5.0)?;
    /// assert_eq!(counts.as_slice(), &[3, 1]);
    /// assert_eq!(edges.as_slice(), &[1.0, 3.0, 5.0]);
    /// # Ok::<(), numers::Error>(())
    /// ```
    fn histogram(self, bins: usize, low: f64, high: f64) -> Result<(Array<usize>, Array<f64>)> {
        // Also catches NaN.
        if bins == 0 || !(low < high && (high - low).is_finite()) {
            return Err(Error::Empty);
        }
        let edges = Array::linspace(low, high, bins + 1)?;
        let mut counts = vec![0; bins];
        let a = self.cast::<f64>();
        let v = a.view();
        // SAFETY: a valid view, and one more edge than counts.
        unsafe { histogram(v.shape(), (v.ptr, v.layout.strides()), edges.as_slice(), &mut counts) };
        Ok((row(counts), edges))
    }
}
