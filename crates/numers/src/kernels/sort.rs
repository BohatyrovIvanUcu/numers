//! Sorting, searching and what builds on it: medians, quantiles, distinct elements.

use crate::kernels::element::Cast;
use crate::kernels::index::row;
use crate::kernels::typed::{Array, AsView, View};
use crate::kernels::walk::{lines, walk};
use crate::{Element, Error, Float, MAX_NDIM, Reduce, Result};
use std::hint::black_box;

/// Calls `run` with pointers to the first elements of every row along `axis`.
///
/// # Safety
/// As for [`crate::kernels::unary`], where only the first element along `axis` is visited.
pub unsafe fn rows<A, O>(
    shape: &[usize],
    axis: usize,
    a: (*const A, &[isize]),
    out: (*mut O, &[isize]),
    mut run: impl FnMut(*const A, *mut O),
) {
    if shape[axis] == 0 {
        return;
    }
    let mut outer = [1; MAX_NDIM];
    outer[..shape.len()].copy_from_slice(shape);
    outer[axis] = 1;
    walk(&outer[..shape.len()], [out.1, a.1], |at, len, step| {
        for i in 0..len as isize {
            // SAFETY: promised by the caller.
            unsafe {
                run(
                    a.0.offset(at[1] + i * step[1]),
                    out.0.offset(at[0] + i * step[0]),
                )
            }
        }
    });
}

/// Sorts every row along `axis`, NaN last. `a` and `out` may be the same array.
///
/// # Safety
/// As for [`crate::kernels::unary`].
pub unsafe fn sort_rows<T: Reduce>(
    shape: &[usize],
    axis: usize,
    a: (*const T, &[isize]),
    out: (*mut T, &[isize]),
) {
    let (n, sa, so) = (shape[axis] as isize, a.1[axis], out.1[axis]);
    let mut keys = Vec::with_capacity(n as usize);
    unsafe {
        rows(shape, axis, a, out, |a, out| {
            keys.clear();
            keys.extend((0..n).map(|i| (*a.offset(i * sa)).key()));
            sort_keys(&mut keys);
            for (i, &key) in keys.iter().enumerate() {
                out.offset(i as isize * so).write(T::from_key(key));
            }
        })
    }
}

fn sort_keys<K: Ord + Copy + Into<u64>>(keys: &mut [K]) {
    if size_of::<K>() == 1 && keys.len() > 64 {
        // Count how often each of the 256 values occurs.
        let mut counts = [(0, None); 256];
        for &key in keys.iter() {
            let slot = &mut counts[key.into() as usize];
            *slot = (slot.0 + 1, Some(key));
        }
        let mut from = 0;
        for (n, key) in counts {
            if let Some(key) = key {
                keys[from..from + n].fill(key);
                from += n;
            }
        }
        return;
    }
    keys.sort_unstable();
}

/// Writes the positions that sort each row along `axis`. Equal elements keep their order.
///
/// # Safety
/// As for [`crate::kernels::unary`].
pub unsafe fn argsort_rows<T: Reduce>(
    shape: &[usize],
    axis: usize,
    a: (*const T, &[isize]),
    out: (*mut usize, &[isize]),
) {
    let (n, sa, so) = (shape[axis], a.1[axis], out.1[axis]);
    let mut pairs = Vec::with_capacity(n);
    unsafe {
        rows(shape, axis, a, out, |a, out| {
            rank(&mut pairs, n, |i| *a.offset(i as isize * sa));
            pairs.sort_unstable();
            for (i, pair) in pairs.iter().enumerate() {
                out.offset(i as isize * so).write(pair.1);
            }
        })
    }
}

/// Pairs of an element and its position. Equal elements have equal keys, -0.0 and 0.0 too.
fn rank<T: Reduce>(pairs: &mut Vec<(T::Mask, usize)>, n: usize, get: impl Fn(usize) -> T) {
    pairs.clear();
    pairs.extend((0..n).map(|i| (get(i).rank(), i)));
}

/// Moves the elements that a sorted row has at `positions`, which ascend, to these positions. All
/// before them are not larger, all after them not smaller.
pub fn select<K: Ord>(row: &mut [K], positions: &[usize]) {
    if row.len() <= 16 {
        return row.sort_unstable(); // as fast, and the same result whatever the positions are
    }
    let mut from = 0;
    for &p in positions {
        if p >= from {
            row[from..].select_nth_unstable(p - from);
            from = p + 1;
        }
    }
}

/// Like [`sort_rows`], but only as much as [`select`] promises.
///
/// # Safety
/// As for [`crate::kernels::unary`]. The `positions` must be smaller than the length of the rows.
pub unsafe fn partition_rows<T: Reduce>(
    shape: &[usize],
    axis: usize,
    positions: &[usize],
    a: (*const T, &[isize]),
    out: (*mut T, &[isize]),
) {
    let (n, sa, so) = (shape[axis] as isize, a.1[axis], out.1[axis]);
    let mut keys = Vec::with_capacity(n as usize);
    unsafe {
        rows(shape, axis, a, out, |a, out| {
            keys.clear();
            keys.extend((0..n).map(|i| (*a.offset(i * sa)).key()));
            select(&mut keys, positions);
            for (i, &key) in keys.iter().enumerate() {
                out.offset(i as isize * so).write(T::from_key(key));
            }
        })
    }
}

/// Like [`argsort_rows`], but only as much as [`select`] promises.
///
/// # Safety
/// As for [`partition_rows`].
pub unsafe fn argpartition_rows<T: Reduce>(
    shape: &[usize],
    axis: usize,
    positions: &[usize],
    a: (*const T, &[isize]),
    out: (*mut usize, &[isize]),
) {
    let (n, sa, so) = (shape[axis], a.1[axis], out.1[axis]);
    let mut pairs = Vec::with_capacity(n);
    unsafe {
        rows(shape, axis, a, out, |a, out| {
            rank(&mut pairs, n, |i| *a.offset(i as isize * sa));
            select(&mut pairs, positions);
            for (i, pair) in pairs.iter().enumerate() {
                out.offset(i as isize * so).write(pair.1);
            }
        })
    }
}

/// Calls `f(sorted, out)` for every row along `axis`, where `sorted(i)` is what the sorted row has
/// at `i`, one of `positions`. Returns false, and may stop early, if a row contains NaN.
///
/// # Safety
/// As for [`partition_rows`], `out` is not touched.
pub unsafe fn quantile_rows<T: Reduce, O>(
    shape: &[usize],
    axis: usize,
    positions: &[usize],
    a: (*const T, &[isize]),
    out: (*mut O, &[isize]),
    mut f: impl FnMut(&dyn Fn(usize) -> T, *mut O),
) -> bool {
    let (n, sa) = (shape[axis] as isize, a.1[axis]);
    let mut keys = Vec::with_capacity(n as usize);
    let mut clean = true;
    unsafe {
        rows(shape, axis, a, out, |a, out| {
            keys.clear();
            keys.extend((0..n).map(|i| (*a.offset(i * sa)).key()));
            clean &= !(T::FLOAT && keys.iter().any(|&key| key > T::HIGHEST.key()));
            if clean {
                select(&mut keys, positions);
                f(&|i| T::from_key(keys[i]), out);
            }
        })
    }
    clean
}

/// Calls `f(sorted, count, out)` for every row along `axis`, ignoring NaNs, where `sorted(i)` is
/// the `i`-th of the `count` non-NaN elements (sorted at `positions(count, &mut at)`). Returns
/// `false` if any row has 0 non-NaN elements, leaving `out` untouched for those rows.
///
/// # Safety
/// As for [`quantile_rows`].
pub unsafe fn nan_quantile_rows<T: Reduce, O>(
    shape: &[usize],
    axis: usize,
    a: (*const T, &[isize]),
    out: (*mut O, &[isize]),
    mut positions: impl FnMut(usize, &mut Vec<usize>),
    mut f: impl FnMut(&dyn Fn(usize) -> T, usize, *mut O),
) -> bool {
    if !T::FLOAT {
        let mut at = Vec::new();
        positions(shape[axis], &mut at);
        at.sort_unstable();
        return unsafe {
            quantile_rows(shape, axis, &at, a, out, |sorted, o| {
                f(sorted, shape[axis], o)
            })
        };
    }
    let (n, sa) = (shape[axis] as isize, a.1[axis]);
    let mut keys = Vec::with_capacity(n as usize);
    let mut at = Vec::new();
    let mut clean = true;
    unsafe {
        rows(shape, axis, a, out, |a, out| {
            keys.clear();
            for i in 0..n {
                let x = *a.offset(i * sa);
                if !x.is_nan() {
                    keys.push(x.key());
                }
            }
            if keys.is_empty() {
                clean = false;
                return;
            }
            let valid = keys.len();
            at.clear();
            positions(valid, &mut at);
            at.sort_unstable();
            select(&mut keys, &at);
            f(&|i| T::from_key(keys[i]), valid, out);
        })
    }
    clean
}

/// Which position [`Array::searchsorted`] finds among equal elements.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Side {
    /// The first suitable one: all elements before it are smaller.
    Left,
    /// The last suitable one: all elements after it are larger.
    Right,
}

/// Writes for every element of `v` where it belongs in the sorted row `get(0)` to `get(n - 1)`.
///
/// # Safety
/// As for [`crate::kernels::unary`], `get` is called for positions below `n`.
pub unsafe fn search<T: Reduce>(
    n: usize,
    get: impl Fn(usize) -> T,
    side: Side,
    shape: &[usize],
    v: (*const T, &[isize]),
    out: (*mut usize, &[isize]),
) {
    let before = |y: T::Mask, x: T::Mask| match side {
        Side::Left => y < x,
        Side::Right => y <= x,
    };
    // NumPy's search without branches, which gives the same results for rows that are not sorted.
    let find = |x: T| {
        let x = x.rank();
        if n == 0 {
            return 0;
        }
        let (mut base, mut len) = (0, n);
        while len > 1 {
            let half = len / 2;
            if before(get(base + half).rank(), x) {
                base += half;
            }
            len -= half;
        }
        base + before(get(base).rank(), x) as usize
    };
    unsafe { in_order(shape, v, out, find) }
}

/// `out = f(a)` in row-major order.
unsafe fn in_order<A: Copy, O>(
    shape: &[usize],
    a: (*const A, &[isize]),
    out: (*mut O, &[isize]),
    f: impl Fn(A) -> O,
) {
    let n = shape.last().map_or(1, |&n| n as isize);
    let last = |s: &[isize]| s.last().copied().unwrap_or(0);
    let (sa, so) = (last(a.1), last(out.1));
    lines(shape, [a.1, out.1], |_, at| {
        for i in 0..n {
            // SAFETY: promised by the caller.
            unsafe {
                out.0
                    .offset(at[1] + i * so)
                    .write(f(*a.0.offset(at[0] + i * sa)))
            }
        }
    });
}

unsafe fn accumulate_map<A: Copy, R: Copy>(
    shape: &[usize],
    axis: usize,
    a: (*const A, &[isize]),
    out: (*mut R, &[isize]),
    map: impl Fn(A) -> R + Sync,
    op: impl Fn(R, R) -> R + Sync,
) {
    let (n, sa, so) = (shape[axis], a.1[axis], out.1[axis]);
    if n == 0 {
        return;
    }
    let inner = (0..shape.len()).all(|i| i == axis || shape[i] == 1 || a.1[i].abs() >= sa.abs());
    unsafe {
        if inner {
            rows(shape, axis, a, out, |a, out| {
                let mut total = map(*a);
                out.write(total);
                for i in 1..n as isize {
                    total = op(total, map(*a.offset(i * sa)));
                    out.offset(i * so).write(total);
                }
            });
            return;
        }
        // A whole slice at a time: that is how the elements lie in memory.
        let mut slice = [1; MAX_NDIM];
        slice[..shape.len()].copy_from_slice(shape);
        slice[axis] = 1;
        let slice = &slice[..shape.len()];
        crate::kernels::walk::unary(slice, a, out, &map);
        for i in 1..n as isize {
            let before = (out.0.offset((i - 1) * so).cast_const(), out.1);
            let next = (a.0.offset(i * sa), a.1);
            crate::kernels::walk::binary(
                slice,
                before,
                next,
                (out.0.offset(i * so), out.1),
                |x, y: A| op(x, map(y)),
            );
        }
    }
}

/// Running totals along `axis`: `out[i] = op(out[i - 1], a[i])`.
///
/// # Safety
/// As for [`crate::kernels::unary`].
pub unsafe fn accumulate<A: Copy + Cast<R>, R: Copy>(
    shape: &[usize],
    axis: usize,
    a: (*const A, &[isize]),
    out: (*mut R, &[isize]),
    op: impl Fn(R, R) -> R + Sync,
) {
    unsafe { accumulate_map(shape, axis, a, out, A::cast, op) }
}

/// Running totals along `axis`, replacing NaN with `nan_fill`.
///
/// # Safety
/// As for [`accumulate`].
pub unsafe fn nan_accumulate<T: Reduce>(
    shape: &[usize],
    axis: usize,
    a: (*const T, &[isize]),
    out: (*mut T::Sum, &[isize]),
    nan_fill: T::Sum,
    op: impl Fn(T::Sum, T::Sum) -> T::Sum + Sync,
) {
    unsafe {
        accumulate_map(
            shape,
            axis,
            a,
            out,
            |x: T| {
                if T::FLOAT && x.is_nan() {
                    nan_fill
                } else {
                    x.cast()
                }
            },
            op,
        )
    }
}

/// Running totals along `axis` with `initial` prepended at index 0 (`out` has `shape[axis] + 1`
/// elements along `axis`).
///
/// # Safety
/// As for [`accumulate`], with `out` having length `shape[axis] + 1` along `axis`.
pub unsafe fn accumulate_initial<A: Copy + Cast<R>, R: Copy>(
    shape: &[usize],
    axis: usize,
    a: (*const A, &[isize]),
    out: (*mut R, &[isize]),
    initial: R,
    op: impl Fn(R, R) -> R + Sync,
) {
    let (n, so) = (shape[axis], out.1[axis]);
    let mut slice = [1; MAX_NDIM];
    slice[..shape.len()].copy_from_slice(shape);
    slice[axis] = 1;
    walk(&slice[..shape.len()], [out.1], |at, len, step| unsafe {
        for i in 0..len as isize {
            out.0.offset(at[0] + i * step[0]).write(initial);
        }
    });
    if n > 0 {
        unsafe { accumulate_map(shape, axis, a, (out.0.offset(so), out.1), A::cast, op) };
    }
}

/// The distinct elements of an array, see [`Array::unique_all`].
#[derive(Debug, Clone, PartialEq)]
pub struct Unique<T> {
    /// The distinct elements in ascending order.
    pub values: Array<T>,
    /// Where each of them occurs first in the flattened array.
    pub indices: Array<usize>,
    /// For every element of the array its position in `values`.
    pub inverse: Array<usize>,
    /// How often each of them occurs.
    pub counts: Array<usize>,
}

/// The sorted distinct elements. Elements with equal keys are equal; NaN equals NaN.
pub fn distinct<T: Reduce>(mut keys: Vec<T::Mask>) -> Vec<T> {
    sort_keys(&mut keys);
    keys.dedup();
    keys.into_iter().map(T::from_key).collect()
}

/// The sorted distinct elements and how often each of them occurs.
pub fn distinct_counts<T: Reduce>(mut keys: Vec<T::Mask>) -> (Vec<T>, Vec<usize>) {
    sort_keys(&mut keys);
    let (mut values, mut counts) = (Vec::new(), Vec::new());
    for run in keys.chunk_by(|a, b| a == b) {
        values.push(T::from_key(run[0]));
        counts.push(run.len());
    }
    (values, counts)
}

/// What [`Unique`] holds, as plain vectors.
pub fn distinct_all<T: Reduce>(data: &[T]) -> (Vec<T>, Vec<usize>, Vec<usize>, Vec<usize>) {
    let mut pairs = Vec::with_capacity(data.len());
    rank(&mut pairs, data.len(), |i| data[i]);
    pairs.sort_unstable();
    let (mut values, mut indices, mut starts) = (vec![], vec![], vec![]);
    let mut inverse = vec![0; data.len()];
    let mut last = None;
    for (at, &(key, i)) in pairs.iter().enumerate() {
        if last != Some(key) {
            last = Some(key);
            values.push(data[i]);
            indices.push(i);
            starts.push(at);
        }
        inverse[i] = values.len() - 1;
    }
    starts.push(data.len());
    let counts = starts.windows(2).map(|w| w[1] - w[0]).collect();
    (values, indices, inverse, counts)
}

/// The value between `a` and `b`, NumPy's formula. Like NumPy, it computes both sides, so that
/// both raise their floating point errors: `-inf + inf` is invalid even where the other is used.
#[inline(always)]
pub fn lerp<F: Float>(a: F, b: F, difference: F, t: F, rest: F, upper: bool) -> F {
    let (low, part) = black_box((a.add(difference.multiply(t)), difference.multiply(rest)));
    if upper { b.subtract(part) } else { low }
}

/// The two positions around the quantile `q` of `n` sorted elements, and how far it is from the
/// first to the second.
pub fn quantile_at(n: usize, q: f64) -> (usize, usize, f64) {
    let at = (n - 1) as f64 * q;
    if at >= (n - 1) as f64 {
        return (n - 1, n - 1, at + 1.0);
    }
    let low = at.floor();
    (low as usize, low as usize + 1, at - low)
}

impl<T: Reduce> View<'_, T> {
    fn flat(&self) -> Array<T> {
        row(self.to_array().into_vec())
    }

    fn along<O>(
        &self,
        axis: usize,
        run: impl FnOnce(&[usize], (*const T, &[isize]), (*mut O, &[isize])),
    ) -> Result<Array<O>> {
        self.check_axis(axis)?;
        let a = (self.ptr, self.layout.strides());
        // SAFETY: every caller writes all elements: rows along `axis` have the same length.
        Ok(unsafe { Array::build(self.shape(), |out, s| run(self.shape(), a, (out, s))) })
    }

    fn along_initial<O>(
        &self,
        axis: usize,
        initial: O,
        op: impl Fn(O, O) -> O + Sync,
    ) -> Result<Array<O>>
    where
        T: Cast<O>,
        O: Copy,
    {
        self.check_axis(axis)?;
        let mut shape = self.shape().to_vec();
        shape[axis] += 1;
        let a = (self.ptr, self.layout.strides());
        // SAFETY: `accumulate_initial` writes all elements of the extended axis.
        Ok(unsafe {
            Array::build(&shape, |out, s| {
                accumulate_initial(self.shape(), axis, a, (out, s), initial, op)
            })
        })
    }

    fn quantiles<O: Element>(
        &self,
        axis: usize,
        positions: &[usize],
        nan: O,
        f: impl Fn(&dyn Fn(usize) -> T) -> O,
    ) -> Result<Array<O>> {
        self.check_axis(axis)?;
        if self.shape()[axis] == 0 {
            return Err(Error::Empty);
        }
        let mut shape = self.shape().to_vec();
        shape[axis] = 1;
        // SAFETY: `out` has one element for each row. Rows with NaN leave it as it is, so start
        // with NaN everywhere and look at each row on its own.
        let mut out = Array::full(&shape, nan)?;
        let strides = out.view().layout;
        let n = [self.shape()[axis]];
        let s = [self.layout.strides()[axis]];
        unsafe {
            let out = (out.as_mut_slice().as_mut_ptr(), strides.strides());
            rows(
                self.shape(),
                axis,
                (self.ptr, self.layout.strides()),
                out,
                |a, o| {
                    quantile_rows(&n, 0, positions, (a, &s), (o, &[0]), |sorted, o| {
                        o.write(f(sorted))
                    });
                },
            );
        }
        shape.remove(axis);
        out.reshape(&shape)
    }

    fn nan_quantiles<O: Element>(
        &self,
        axis: usize,
        nan: O,
        mut positions: impl FnMut(usize, &mut Vec<usize>),
        mut f: impl FnMut(&dyn Fn(usize) -> T, usize) -> O,
    ) -> Result<Array<O>> {
        self.check_axis(axis)?;
        if self.shape()[axis] == 0 {
            return Err(Error::Empty);
        }
        let mut shape = self.shape().to_vec();
        shape[axis] = 1;
        let mut out = Array::full(&shape, nan)?;
        let strides = out.view().layout;
        let n = [self.shape()[axis]];
        let s = [self.layout.strides()[axis]];
        unsafe {
            let out = (out.as_mut_slice().as_mut_ptr(), strides.strides());
            rows(
                self.shape(),
                axis,
                (self.ptr, self.layout.strides()),
                out,
                |a, o| {
                    nan_quantile_rows(
                        &n,
                        0,
                        (a, &s),
                        (o, &[0]),
                        &mut positions,
                        |sorted, count, o| o.write(f(sorted, count)),
                    );
                },
            );
        }
        shape.remove(axis);
        out.reshape(&shape)
    }
}

macro_rules! sorting {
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

sorting! {
    /// All elements in ascending order, NaN last, in one row.
    ///
    /// ```
    /// # use numers::Array;
    /// let a = Array::from_vec(vec![3, 1, 2, 9, 7, 8], &[2, 3])?;
    /// assert_eq!(a.sort().as_slice(), &[1, 2, 3, 7, 8, 9]);
    /// assert_eq!(a.sort_axis(1)?.as_slice(), &[1, 2, 3, 7, 8, 9]);
    /// assert_eq!(a.argsort_axis(0)?.as_slice(), &[0, 0, 0, 1, 1, 1]);
    /// # Ok::<(), numers::Error>(())
    /// ```
    fn sort(self) -> Array<T> { self.flat().sort_axis(0).expect("one axis") }
    /// The array with every row along an axis sorted.
    fn sort_axis(self, axis: usize) -> Result<Array<T>> {
        self.along(axis, |shape, a, out| unsafe { sort_rows(shape, axis, a, out) })
    }
    /// The positions in the flattened array that sort it. Equal elements keep their order.
    fn argsort(self) -> Array<usize> { self.flat().argsort_axis(0).expect("one axis") }
    /// The positions that sort every row along an axis. Equal elements keep their order.
    fn argsort_axis(self, axis: usize) -> Result<Array<usize>> {
        self.along(axis, |shape, a, out| unsafe { argsort_rows(shape, axis, a, out) })
    }
    /// The running sums of the flattened array.
    ///
    /// ```
    /// # use numers::Array;
    /// let a = Array::from_vec(vec![1_i64, 2, 3, 4], &[2, 2])?;
    /// assert_eq!(a.cumsum().as_slice(), &[1, 3, 6, 10]);
    /// assert_eq!(a.cumprod_axis(0)?.as_slice(), &[1, 2, 3, 8]);
    /// # Ok::<(), numers::Error>(())
    /// ```
    fn cumsum(self) -> Array<T::Sum> { self.flat().cumsum_axis(0).expect("one axis") }
    /// The running sums along an axis.
    fn cumsum_axis(self, axis: usize) -> Result<Array<T::Sum>> {
        self.along(axis, |shape, a, out| unsafe { accumulate(shape, axis, a, out, T::Sum::add) })
    }
    /// The running products of the flattened array.
    fn cumprod(self) -> Array<T::Sum> { self.flat().cumprod_axis(0).expect("one axis") }
    /// The running products along an axis.
    fn cumprod_axis(self, axis: usize) -> Result<Array<T::Sum>> {
        self.along(axis, |shape, a, out| unsafe { accumulate(shape, axis, a, out, T::Sum::multiply) })
    }
    /// The running sums of the flattened array, treating NaNs as zero.
    ///
    /// ```
    /// # use numers::Array;
    /// let a = Array::from_vec(vec![1.0, f64::NAN, 3.0], &[3])?;
    /// assert_eq!(a.nancumsum().as_slice(), &[1.0, 1.0, 4.0]);
    /// assert_eq!(a.nancumprod().as_slice(), &[1.0, 1.0, 3.0]);
    /// # Ok::<(), numers::Error>(())
    /// ```
    fn nancumsum(self) -> Array<T::Sum> { self.flat().nancumsum_axis(0).expect("one axis") }
    /// The running sums along an axis, treating NaNs as zero.
    fn nancumsum_axis(self, axis: usize) -> Result<Array<T::Sum>> {
        self.along(axis, |shape, a, out| unsafe {
            nan_accumulate(shape, axis, a, out, T::Sum::default(), T::Sum::add)
        })
    }
    /// The running products of the flattened array, treating NaNs as one.
    fn nancumprod(self) -> Array<T::Sum> { self.flat().nancumprod_axis(0).expect("one axis") }
    /// The running products along an axis, treating NaNs as one.
    fn nancumprod_axis(self, axis: usize) -> Result<Array<T::Sum>> {
        self.along(axis, |shape, a, out| unsafe {
            nan_accumulate(shape, axis, a, out, T::ONE, T::Sum::multiply)
        })
    }
    /// The Array API running sums of a 1-D array, optionally prepending `0`.
    ///
    /// ```
    /// # use numers::Array;
    /// let a = Array::from_vec(vec![1_i64, 2, 3], &[3])?;
    /// assert_eq!(a.cumulative_sum(true)?.as_slice(), &[0, 1, 3, 6]);
    /// assert_eq!(a.cumulative_prod(true)?.as_slice(), &[1, 1, 2, 6]);
    /// # Ok::<(), numers::Error>(())
    /// ```
    fn cumulative_sum(self, include_initial: bool) -> Result<Array<T::Sum>> {
        if self.shape().len() != 1 {
            return Err(Error::ShapeMismatch);
        }
        self.cumulative_sum_axis(0, include_initial)
    }
    /// The Array API running sums along `axis`, optionally prepending `0`.
    fn cumulative_sum_axis(self, axis: usize, include_initial: bool) -> Result<Array<T::Sum>> {
        if include_initial {
            self.along_initial(axis, T::Sum::default(), T::Sum::add)
        } else {
            self.cumsum_axis(axis)
        }
    }
    /// The Array API running products of a 1-D array, optionally prepending `1`.
    fn cumulative_prod(self, include_initial: bool) -> Result<Array<T::Sum>> {
        if self.shape().len() != 1 {
            return Err(Error::ShapeMismatch);
        }
        self.cumulative_prod_axis(0, include_initial)
    }
    /// The Array API running products along `axis`, optionally prepending `1`.
    fn cumulative_prod_axis(self, axis: usize, include_initial: bool) -> Result<Array<T::Sum>> {
        if include_initial {
            self.along_initial(axis, T::ONE, T::Sum::multiply)
        } else {
            self.cumprod_axis(axis)
        }
    }
    /// The middle of the sorted elements, or the average of the two in the middle. NaN if the array
    /// contains NaN or nothing.
    ///
    /// ```
    /// # use numers::Array;
    /// let a = Array::from_vec(vec![7, 1, 3, 2], &[4])?;
    /// assert_eq!((a.median(), a.quantile(0.25)), (2.5, 1.75));
    /// # Ok::<(), numers::Error>(())
    /// ```
    fn median(self) -> T::Mean {
        self.flat().median_axis(0).map_or(T::Mean::from_f64(f64::NAN), |a| a.as_slice()[0])
    }
    /// The medians along an axis, which disappears.
    fn median_axis(self, axis: usize) -> Result<Array<T::Mean>> {
        self.check_axis(axis)?;
        let n = self.shape()[axis];
        let (low, high) = (n.saturating_sub(1) / 2, n / 2);
        self.quantiles(axis, &[low, high], T::Mean::from_f64(f64::NAN), |sorted| {
            if low == high {
                return sorted(low).cast();
            }
            let (a, b): (T::Mean, T::Mean) = (sorted(low).cast(), sorted(high).cast());
            T::average(a.add(b), 2.0)
        })
    }
    /// The median, ignoring NaNs. NaN if empty or all-NaN.
    ///
    /// ```
    /// # use numers::Array;
    /// let a = Array::from_vec(vec![7.0, f64::NAN, 1.0, 3.0, 2.0], &[5])?;
    /// assert_eq!((a.nanmedian(), a.nanquantile(0.25)), (2.5, 1.75));
    /// # Ok::<(), numers::Error>(())
    /// ```
    fn nanmedian(self) -> T::Mean {
        self.flat().nanmedian_axis(0).map_or(T::Mean::from_f64(f64::NAN), |a| a.as_slice()[0])
    }
    /// The medians along an axis, ignoring NaNs.
    fn nanmedian_axis(self, axis: usize) -> Result<Array<T::Mean>> {
        if !T::FLOAT {
            return self.median_axis(axis);
        }
        self.nan_quantiles(
            axis,
            T::Mean::from_f64(f64::NAN),
            |m, at| {
                at.push((m - 1) / 2);
                at.push(m / 2);
            },
            |sorted, m| {
                let (low, high) = ((m - 1) / 2, m / 2);
                if low == high {
                    return sorted(low).cast();
                }
                let (a, b): (T::Mean, T::Mean) = (sorted(low).cast(), sorted(high).cast());
                T::average(a.add(b), 2.0)
            },
        )
    }
    /// The value below which the part `q` of the elements lies, 0.5 for the median, with linear
    /// interpolation. NaN if the array contains NaN or nothing. Panics if `q` is not from 0 to 1.
    fn quantile(self, q: f64) -> f64 {
        self.flat().quantile_axis(q, 0).map_or(f64::NAN, |a| a.as_slice()[0])
    }
    /// The quantiles along an axis, which disappears. Panics if `q` is not from 0 to 1.
    fn quantile_axis(self, q: f64, axis: usize) -> Result<Array<f64>> {
        assert!((0.0..=1.0).contains(&q), "quantiles lie between 0 and 1");
        self.check_axis(axis)?;
        let (low, high, t) = quantile_at(self.shape()[axis].max(1), q);
        self.quantiles(axis, &[low, high], f64::NAN, |sorted| {
            let (a, b): (f64, f64) = (sorted(low).cast(), sorted(high).cast());
            lerp(a, b, b - a, t, 1.0 - t, t >= 0.5)
        })
    }
    /// The quantile `q` with linear interpolation, ignoring NaNs. Panics if `q` is not in `0..=1`.
    fn nanquantile(self, q: f64) -> f64 {
        self.flat().nanquantile_axis(q, 0).map_or(f64::NAN, |a| a.as_slice()[0])
    }
    /// The quantiles along an axis, ignoring NaNs. Panics if `q` is not in `0..=1`.
    fn nanquantile_axis(self, q: f64, axis: usize) -> Result<Array<f64>> {
        assert!((0.0..=1.0).contains(&q), "quantiles lie between 0 and 1");
        if !T::FLOAT {
            return self.quantile_axis(q, axis);
        }
        self.nan_quantiles(
            axis,
            f64::NAN,
            |m, at| {
                let (low, high, _) = quantile_at(m, q);
                at.push(low);
                at.push(high);
            },
            |sorted, m| {
                let (low, high, t) = quantile_at(m, q);
                let (a, b): (f64, f64) = (sorted(low).cast(), sorted(high).cast());
                lerp(a, b, b - a, t, 1.0 - t, t >= 0.5)
            },
        )
    }
    /// Where the elements of `v` belong in this sorted array with one axis.
    ///
    /// ```
    /// # use numers::{Array, Side};
    /// let a = Array::from_vec(vec![10, 20, 20, 30], &[4])?;
    /// let v = Array::from_vec(vec![20, 99], &[2])?;
    /// assert_eq!(a.searchsorted(&v, Side::Left)?.as_slice(), &[1, 4]);
    /// assert_eq!(a.searchsorted(&v, Side::Right)?.as_slice(), &[3, 4]);
    /// # Ok::<(), numers::Error>(())
    /// ```
    fn searchsorted(self, v: &impl AsView<T>, side: Side) -> Result<Array<usize>> {
        let &[n] = self.shape() else { return Err(Error::ShapeMismatch) };
        let (v, s) = (v.as_view(), self.layout.strides()[0]);
        // SAFETY: both are valid views, the output is fresh memory.
        Ok(unsafe {
            let get = |i| *self.ptr.offset(i as isize * s);
            let a = (v.ptr, v.layout.strides());
            Array::build(v.shape(), |out, so| search(n, get, side, v.shape(), a, (out, so)))
        })
    }
    /// The distinct elements in ascending order. All NaN count as one.
    ///
    /// ```
    /// # use numers::Array;
    /// let a = Array::from_vec(vec![5, 2, 5, 2, 7], &[5])?;
    /// assert_eq!(a.unique().as_slice(), &[2, 5, 7]);
    /// let all = a.unique_all();
    /// assert_eq!(all.counts.as_slice(), &[2, 2, 1]);
    /// assert_eq!(all.inverse.as_slice(), &[1, 0, 1, 0, 2]);
    /// # Ok::<(), numers::Error>(())
    /// ```
    fn unique(self) -> Array<T> {
        let values = distinct::<T>(self.flat().as_slice().iter().map(|x| x.rank()).collect());
        row(values)
    }
    /// The distinct elements, where they are and how often they occur.
    fn unique_all(self) -> Unique<T> {
        let (values, indices, inverse, counts) = distinct_all(self.flat().as_slice());
        Unique {
            values: row(values),
            indices: row(indices),
            inverse: Array::from_vec(inverse, self.shape()).expect("one for each element"),
            counts: row(counts),
        }
    }
}
