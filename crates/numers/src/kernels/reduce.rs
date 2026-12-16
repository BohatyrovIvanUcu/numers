//! Sums, extremes and averages of an array or along one of its axes.

use crate::kernels::element::{Cast, Float, Reduce};
use crate::kernels::typed::{Array, AsView, View};
use crate::kernels::walk::{Plan, simd, walk};
use crate::{Bits, Element, Error, MAX_NDIM, Number, Result};

/// Combines `get(from)` to `get(from + n - 1)`, for `n > 0`.
///
/// With 8 lanes this is NumPy's pairwise sum, to the bit: the rounding error grows with log(n). One
/// lane goes strictly from left to right.
///
/// The two halves of long rows are summed on two threads: the same sums, so the same bits.
///
/// # Safety
/// `get` and `op` may be called from several threads at once.
macro_rules! pairwise {
    ($(#[$attr:meta])* $name:ident) => {
        $(#[$attr])*
        unsafe fn $name<const L: usize, R: Copy>(
            from: usize,
            n: usize,
            get: &impl Fn(usize) -> R,
            op: &impl Fn(R, R) -> R,
        ) -> R {
            if L == 1 || n <= 128 {
                return block::<L, R>(from, n, get, op);
            }
            let half = n / 2 - n / 2 % L;
            let (a, b) = unsafe {
                if n >= 1 << 18 {
                    crate::kernels::par::join(
                        || $name::<L, R>(from, half, get, op),
                        || $name::<L, R>(from + half, n - half, get, op),
                    )
                } else {
                    (
                        $name::<L, R>(from, half, get, op),
                        $name::<L, R>(from + half, n - half, get, op),
                    )
                }
            };
            op(a, b)
        }
    };
}
pairwise!(pairwise);
#[cfg(target_arch = "x86_64")]
pairwise!(
    #[target_feature(enable = "avx2,fma")]
    pairwise_avx2
);
#[cfg(target_arch = "x86_64")]
pairwise!(
    #[target_feature(enable = "avx512f,avx512cd,avx512bw,avx512dq,avx512vl,avx2,fma")]
    pairwise_avx512
);

#[inline(always)]
fn block<const L: usize, R: Copy>(
    from: usize,
    n: usize,
    get: &impl Fn(usize) -> R,
    op: &impl Fn(R, R) -> R,
) -> R {
    if L == 1 || n < L {
        return (from + 1..from + n).fold(get(from), |r, i| op(r, get(i)));
    }
    let mut r: [R; L] = std::array::from_fn(|j| get(from + j));
    let even = n - n % L;
    for i in (L..even).step_by(L) {
        // First load, then combine: that is what the compiler turns into SIMD.
        let x: [R; L] = std::array::from_fn(|j| get(from + i + j));
        for j in 0..L {
            r[j] = op(r[j], x[j]);
        }
    }
    let mut width = L;
    while width > 1 {
        width /= 2;
        for j in 0..width {
            r[j] = op(r[2 * j], r[2 * j + 1]);
        }
    }
    (from + even..from + n).fold(r[0], |r, i| op(r, get(i)))
}

/// [`pairwise`] from the start, compiled for [`crate::kernels::walk::level`].
///
/// # Safety
/// `get` and `op` may be called from several threads at once: they may only read memory that
/// nothing writes meanwhile.
#[inline(always)]
unsafe fn combine<const L: usize, R: Copy>(
    n: usize,
    get: impl Fn(usize) -> R,
    op: &impl Fn(R, R) -> R,
) -> R {
    use crate::kernels::walk::{Level, level};
    #[cfg(target_arch = "x86_64")]
    match level() {
        // SAFETY: the processor has what the level needs.
        Level::Avx512 => return unsafe { pairwise_avx512::<L, R>(0, n, &get, op) },
        Level::Avx2 => return unsafe { pairwise_avx2::<L, R>(0, n, &get, op) },
        Level::Generic => {}
    }
    unsafe { pairwise::<L, R>(0, n, &get, op) }
}

/// `out = op(out, load(a, b))` for every element of `shape`. Strides count elements; those of `out`
/// are 0 along the axes that disappear. `out` holds the start values.
///
/// `L` is the number of lanes, see `pairwise`. Longer rows are summed in pieces of `chunk`.
///
/// A whole array that is not one run of elements goes into one result in pieces of `buffer`
/// elements, in the order of the walk, as NumPy does with its buffer: 8192 for `np.sum`, all of
/// them for a sum over a temporary array, such as the squares in `np.var`.
///
/// # Safety
/// As for [`crate::kernels::binary`], and `out` must be initialized.
#[allow(clippy::too_many_arguments)]
pub unsafe fn fold<const L: usize, A: Copy, B: Copy, R: Copy>(
    shape: &[usize],
    a: (*const A, &[isize]),
    b: (*const B, &[isize]),
    out: (*mut R, &[isize]),
    load: impl Fn(A, B) -> R,
    op: impl Fn(R, R) -> R,
    chunk: usize,
    buffer: usize,
) {
    if L > 1 && out.1.iter().all(|&s| s == 0) {
        let plan = Plan::new(shape, [a.1, b.1]);
        if let Some(plan) = plan.filter(|p| p.inner > 0) {
            return unsafe { buffered::<L, A, B, R>(&plan, a.0, b.0, out.0, load, op, buffer) };
        }
    }
    walk(shape, [out.1, a.1, b.1], |at, len, step| unsafe {
        let p = (out.0.offset(at[0]), a.0.offset(at[1]), b.0.offset(at[2]));
        simd(
            #[inline(always)]
            || fold_run::<L, A, B, R>(p, len, step, &load, &op, chunk),
        )
    });
}

/// The size of NumPy's buffer, in elements: `np.getbufsize()`.
pub const NUMPY_BUFFER: usize = 8192;

/// A whole array into one result, when it is not one run of elements: as NumPy, which copies
/// pieces of `buffer` elements to a buffer, sums each pairwise and adds them up one after another.
/// The pieces are summed on several threads.
///
/// # Safety
/// As for [`fold`].
unsafe fn buffered<const L: usize, A: Copy, B: Copy, R: Copy>(
    plan: &Plan<2>,
    a: *const A,
    b: *const B,
    out: *mut R,
    load: impl Fn(A, B) -> R,
    op: impl Fn(R, R) -> R,
    buffer: usize,
) {
    let n = plan.len();
    // NumPy fills its buffer with whole rows when they fit.
    let row = plan.dims[plan.inner];
    let buffer = if row <= buffer {
        buffer - buffer % row
    } else {
        buffer
    };
    let piece_len = buffer.clamp(1, n);
    let count = n.div_ceil(piece_len);
    let mut sums: Vec<R> = Vec::with_capacity(count);
    let slots = sums.as_mut_ptr() as usize; // an address, so that threads may share it
    let sum = |piece: usize| {
        let mut buffer = Vec::with_capacity(piece_len);
        let to = n.min((piece + 1) * piece_len);
        plan.range(piece * piece_len, to, |at, len, step| unsafe {
            for i in 0..len as isize {
                buffer.push(load(
                    *a.offset(at[0] + i * step[0]),
                    *b.offset(at[1] + i * step[1]),
                ));
            }
        });
        // SAFETY: the buffer is this thread's own.
        unsafe { combine::<L, R>(buffer.len(), |i| buffer[i], &op) }
    };
    // SAFETY: every piece writes its own slot; the array is only read.
    unsafe {
        crate::kernels::par::pieces(count, 8, |from, to| {
            for piece in from..to {
                (slots as *mut R).add(piece).write(sum(piece));
            }
        });
        sums.set_len(count);
        *out = sums.into_iter().fold(*out, &op);
    }
}

#[inline(always)]
unsafe fn fold_run<const L: usize, A: Copy, B: Copy, R: Copy>(
    (o, a, b): (*mut R, *const A, *const B),
    len: usize,
    step: [isize; 3],
    load: &impl Fn(A, B) -> R,
    op: &impl Fn(R, R) -> R,
    chunk: usize,
) {
    unsafe {
        match step {
            [0, 1, 1] => {
                *o = op(*o, combine::<L, R>(len, |i| load(*a.add(i), *b.add(i)), op));
            }
            [0, sa, sb] if sb != 0 => {
                let get = |i| load(*a.offset(i as isize * sa), *b.offset(i as isize * sb));
                *o = op(*o, combine::<L, R>(len, get, op));
            }
            [0, sa, _] => {
                let b = *b;
                if L == 1 {
                    // One running result through all rows, as in NumPy.
                    macro_rules! row {
                        ($step:expr) => {
                            (0..len as isize).fold(*o, |r, i| op(r, load(*a.offset(i * $step), b)))
                        };
                    }
                    *o = if sa == 1 { row!(1) } else { row!(sa) };
                    return;
                }
                for from in (0..len).step_by(chunk) {
                    let (a, n) = (a.offset(from as isize * sa), chunk.min(len - from));
                    let sum = if sa == 1 {
                        combine::<L, R>(n, |i| load(*a.add(i), b), op)
                    } else {
                        combine::<L, R>(n, |i| load(*a.offset(i as isize * sa), b), op)
                    };
                    *o = op(*o, sum);
                }
            }
            [1, 1, 0] => {
                let b = *b;
                for i in 0..len {
                    *o.add(i) = op(*o.add(i), load(*a.add(i), b));
                }
            }
            [1, 0, 1] => {
                let a = *a;
                for i in 0..len {
                    *o.add(i) = op(*o.add(i), load(a, *b.add(i)));
                }
            }
            [1, 1, 1] => {
                for i in 0..len {
                    *o.add(i) = op(*o.add(i), load(*a.add(i), *b.add(i)));
                }
            }
            [so, sa, sb] => {
                for i in 0..len as isize {
                    let o = o.offset(i * so);
                    *o = op(*o, load(*a.offset(i * sa), *b.offset(i * sb)));
                }
            }
        }
    }
}

/// Whether `test` holds for any element. Stops early.
///
/// # Safety
/// As for [`crate::kernels::unary`].
pub unsafe fn any<T: Reduce>(
    shape: &[usize],
    a: (*const T, &[isize]),
    test: impl Fn(T) -> bool,
) -> bool {
    const PIECE: usize = 4096;
    let or = T::Mask::bitwise_or;
    let mut found = false;
    walk(shape, [a.1], |at, len, [step]| unsafe {
        let a = a.0.offset(at[0]);
        let mut from = 0;
        while !found && from < len {
            let n = PIECE.min(len - from);
            let get = |i: usize| T::mask(test(*a.offset((from + i) as isize * step)));
            found = combine::<1, _>(n, get, &or).truthy();
            from += n;
        }
    });
    found
}

/// The larger of two elements, or the smaller one.
///
/// `better` never sees NaN in a row of elements: checking for it once per piece is much faster.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Extreme {
    Largest,
    Smallest,
}

impl Extreme {
    /// NaN if either is NaN.
    #[inline(always)]
    fn pick<T: Reduce>(self, a: T, b: T) -> T {
        match self {
            Extreme::Largest => a.maximum(b),
            Extreme::Smallest => a.minimum(b),
        }
    }

    /// Non-NaN element wins; NaN only if both are NaN.
    #[inline(always)]
    fn f_pick<T: Reduce>(self, a: T, b: T) -> T {
        match self {
            Extreme::Largest => a.fmax(b),
            Extreme::Smallest => a.fmin(b),
        }
    }

    /// The worst possible element, or infinity.
    pub fn start<T: Reduce>(self) -> T {
        match self {
            Extreme::Largest => T::LOWEST,
            Extreme::Smallest => T::HIGHEST,
        }
    }

    /// Quiet NaN for float types, or [`Extreme::start`] for non-floats.
    pub fn nan_start<T: Reduce>(self) -> T {
        if T::FLOAT {
            T::quiet_nan()
        } else {
            self.start()
        }
    }
}

/// The extreme of a row of `n > 0` elements and the position of the first one. NaN wins.
#[inline(always)]
#[allow(clippy::eq_op)] // only NaN differs from itself
unsafe fn extreme_of<T: Reduce>(
    n: usize,
    get: impl Fn(usize) -> T,
    what: Extreme,
    position: bool,
) -> (T, usize) {
    let size = if T::FLOAT { 1024 } else { 4096 }; // of a piece
    let (mut best, mut piece) = (get(0), 0);
    for from in (0..n).step_by(size) {
        let len = size.min(n - from);
        let get = |i: usize| get(from + i);
        macro_rules! row {
            ($op:expr) => {
                // SAFETY: `get` reads the array, which nothing writes.
                unsafe {
                    if T::FLOAT {
                        combine::<16, T>(len, get, &$op)
                    } else {
                        combine::<1, T>(len, get, &$op)
                    }
                }
            };
        }
        let here = match what {
            Extreme::Largest => row!(|a: T, b: T| if a > b { a } else { b }),
            Extreme::Smallest => row!(|a: T, b: T| if a < b { a } else { b }),
        };
        if T::FLOAT {
            let nan = |i: usize| T::mask(get(i) != get(i));
            // SAFETY: as above.
            if unsafe { combine::<1, _>(len, nan, &T::Mask::bitwise_or) }.truthy() {
                let i = (0..len).position(|i| nan(i).truthy()).unwrap_or(0);
                return (get(i), from + i);
            }
        }
        let new = what.pick(best, here);
        if new != best {
            (best, piece) = (new, from);
        }
    }
    let mut at = piece;
    while position && get(at) != best {
        at += 1;
    }
    (best, at)
}

/// Like [`fold`] with the larger or smaller element of two. `out` holds [`Extreme::start`].
///
/// # Safety
/// As for [`fold`].
pub unsafe fn extreme<T: Reduce>(
    shape: &[usize],
    a: (*const T, &[isize]),
    out: (*mut T, &[isize]),
    what: Extreme,
) {
    walk(shape, [out.1, a.1], |at, len, step| unsafe {
        let (o, a) = (out.0.offset(at[0]), a.0.offset(at[1]));
        simd(
            #[inline(always)]
            || extreme_run::<T>(o, a, len, step, what),
        )
    });
}

#[inline(always)]
unsafe fn extreme_run<T: Reduce>(
    o: *mut T,
    a: *const T,
    len: usize,
    step: [isize; 2],
    what: Extreme,
) {
    unsafe {
        match step {
            [0, 1] => {
                let (x, _) = extreme_of::<T>(len, |i| *a.add(i), what, false);
                *o = what.pick(*o, x);
            }
            [0, s] => {
                let (x, _) = extreme_of::<T>(len, |i| *a.offset(i as isize * s), what, false);
                *o = what.pick(*o, x);
            }
            [1, 1] => {
                for i in 0..len {
                    *o.add(i) = what.pick(*o.add(i), *a.add(i));
                }
            }
            [so, sa] => {
                for i in 0..len as isize {
                    *o.offset(i * so) = what.pick(*o.offset(i * so), *a.offset(i * sa));
                }
            }
        }
    }
}

/// Writes the position of the first extreme along `axis` to `out`. NaN counts as the extreme.
///
/// # Safety
/// As for [`crate::kernels::unary`], where `out` has one element along `axis`. `axis` must not be empty.
pub unsafe fn arg<T: Reduce>(
    shape: &[usize],
    axis: usize,
    a: (*const T, &[isize]),
    out: (*mut usize, &[isize]),
    what: Extreme,
) {
    unsafe {
        arg_walk(shape, axis, a, out, |row, n, s| arg_run(row, n, s, what));
    }
}

/// Writes the position of the first non-NaN extreme along `axis` to `out`. Returns `false` if any
/// slice along `axis` contains only NaNs.
///
/// # Safety
/// As for [`arg`].
pub unsafe fn nan_arg<T: Reduce>(
    shape: &[usize],
    axis: usize,
    a: (*const T, &[isize]),
    out: (*mut usize, &[isize]),
    what: Extreme,
) -> bool {
    if !T::FLOAT {
        unsafe { arg(shape, axis, a, out, what) };
        return true;
    }
    let mut all_valid = true;
    unsafe {
        arg_walk(shape, axis, a, out, |row, n, s| {
            let (idx, valid) = if s == 1 {
                let (_, idx, valid) = nan_extreme_of::<T>(n, |i| *row.add(i), what, true);
                (idx, valid)
            } else {
                let (_, idx, valid) =
                    nan_extreme_of::<T>(n, |i| *row.offset(i as isize * s), what, true);
                (idx, valid)
            };
            all_valid &= valid;
            idx
        });
    }
    all_valid
}

unsafe fn arg_walk<T: Reduce>(
    shape: &[usize],
    axis: usize,
    a: (*const T, &[isize]),
    out: (*mut usize, &[isize]),
    mut find: impl FnMut(*const T, usize, isize) -> usize,
) {
    let mut outer = [1; MAX_NDIM];
    outer[..shape.len()].copy_from_slice(shape);
    outer[axis] = 1;
    let (n, s) = (shape[axis], a.1[axis]);
    walk(
        &outer[..shape.len()],
        [out.1, a.1],
        |at, len, step| unsafe {
            for i in 0..len as isize {
                let row = a.0.offset(at[1] + i * step[1]);
                let o = out.0.offset(at[0] + i * step[0]);
                o.write(simd(
                    #[inline(always)]
                    || find(row, n, s),
                ));
            }
        },
    );
}

#[inline(always)]
unsafe fn arg_run<T: Reduce>(a: *const T, n: usize, step: isize, what: Extreme) -> usize {
    unsafe {
        if step == 1 {
            extreme_of::<T>(n, |i| *a.add(i), what, true).1
        } else {
            extreme_of::<T>(n, |i| *a.offset(i as isize * step), what, true).1
        }
    }
}

/// The non-NaN extreme of a row of `n > 0` elements and the position of the first one.
/// Returns `(_, 0, false)` if all elements are NaN.
#[inline(always)]
unsafe fn nan_extreme_of<T: Reduce>(
    n: usize,
    get: impl Fn(usize) -> T,
    what: Extreme,
    position: bool,
) -> (T, usize, bool) {
    if !T::FLOAT {
        let (v, at) = unsafe { extreme_of::<T>(n, get, what, position) };
        return (v, at, true);
    }
    const SIZE: usize = 1024;
    let (mut best, mut piece) = (T::quiet_nan(), 0);
    for from in (0..n).step_by(SIZE) {
        let len = SIZE.min(n - from);
        // SAFETY: `get` reads the array, which nothing writes.
        let here = unsafe { combine::<16, T>(len, |i| get(from + i), &|a, b| what.f_pick(a, b)) };
        if !here.is_nan()
            && (best.is_nan()
                || match what {
                    Extreme::Largest => here > best,
                    Extreme::Smallest => here < best,
                })
        {
            (best, piece) = (here, from);
        }
    }
    if best.is_nan() {
        return (best, 0, false);
    }
    let mut at = piece;
    while position && get(at) != best {
        at += 1;
    }
    (best, at, true)
}

/// Like [`extreme`], ignoring NaNs. `out` holds [`Extreme::nan_start`].
///
/// # Safety
/// As for [`extreme`].
pub unsafe fn nan_extreme<T: Reduce>(
    shape: &[usize],
    a: (*const T, &[isize]),
    out: (*mut T, &[isize]),
    what: Extreme,
) {
    if !T::FLOAT {
        return unsafe { extreme(shape, a, out, what) };
    }
    walk(shape, [out.1, a.1], |at, len, step| unsafe {
        let (o, a) = (out.0.offset(at[0]), a.0.offset(at[1]));
        simd(
            #[inline(always)]
            || nan_extreme_run::<T>(o, a, len, step, what),
        )
    });
}

#[inline(always)]
unsafe fn nan_extreme_run<T: Reduce>(
    o: *mut T,
    a: *const T,
    len: usize,
    step: [isize; 2],
    what: Extreme,
) {
    unsafe {
        match step {
            [0, 1] => {
                let (x, _, _) = nan_extreme_of::<T>(len, |i| *a.add(i), what, false);
                *o = what.f_pick(*o, x);
            }
            [0, s] => {
                let (x, _, _) =
                    nan_extreme_of::<T>(len, |i| *a.offset(i as isize * s), what, false);
                *o = what.f_pick(*o, x);
            }
            [1, 1] => {
                for i in 0..len {
                    *o.add(i) = what.f_pick(*o.add(i), *a.add(i));
                }
            }
            [so, sa] => {
                for i in 0..len as isize {
                    *o.offset(i * so) = what.f_pick(*o.offset(i * so), *a.offset(i * sa));
                }
            }
        }
    }
}

impl<T: Copy> View<'_, T> {
    /// A result full of `start`, for everything or for one axis. `run` gets its pointer and its
    /// strides in the dimensions of `self`.
    fn reduce<R: Copy>(
        &self,
        axis: Option<usize>,
        start: R,
        run: impl FnOnce(*mut R, &[isize]),
    ) -> Result<Array<R>> {
        let (mut shape, ndim) = ([1; MAX_NDIM], self.shape().len());
        let mut left = [0; MAX_NDIM];
        let mut kept = 0;
        shape[..ndim].copy_from_slice(self.shape());
        if let Some(axis) = axis {
            self.check_axis(axis)?;
            for i in (0..ndim).filter(|&i| i != axis) {
                left[kept] = shape[i];
                kept += 1;
            }
        }
        let count = left[..kept].iter().product();
        let mut out = Array::from_vec(vec![start; count], &left[..kept])?;
        let mut strides = [0; MAX_NDIM];
        let packed = out.view();
        let mut from = packed.layout.strides().iter();
        for i in (0..ndim).filter(|&i| axis.is_some_and(|axis| i != axis)) {
            strides[i] = *from.next().expect("one stride for every axis that is left");
        }
        run(out.as_mut_slice().as_mut_ptr(), &strides[..ndim]);
        Ok(out)
    }

    fn fold<const L: usize, R: Copy>(
        &self,
        axis: Option<usize>,
        start: R,
        load: impl Fn(T) -> R,
        op: impl Fn(R, R) -> R,
    ) -> Result<Array<R>> {
        let a = (self.ptr, self.layout.strides());
        let zeros = [0; MAX_NDIM];
        let b = (std::ptr::from_ref(&()), &zeros[..self.shape().len()]);
        // SAFETY: `out` has the shape of the result, the strides of the lost axes are 0.
        self.reduce(axis, start, |out, strides| unsafe {
            let out = (out, strides);
            fold::<L, T, (), R>(
                self.shape(),
                a,
                b,
                out,
                |x, _| load(x),
                op,
                usize::MAX,
                NUMPY_BUFFER,
            )
        })
    }

    pub(crate) fn check_axis(&self, axis: usize) -> Result<()> {
        let ndim = self.shape().len();
        if axis < ndim {
            Ok(())
        } else {
            Err(Error::AxisOutOfRange { axis, ndim })
        }
    }

    fn count(&self, axis: Option<usize>) -> usize {
        match axis {
            Some(axis) => self.shape().get(axis).copied().unwrap_or(0),
            None => self.shape().iter().product(),
        }
    }
}

impl<T: Reduce> View<'_, T> {
    fn sums(&self, axis: Option<usize>) -> Result<Array<T::Sum>> {
        let zero = T::Sum::default();
        if T::FLOAT {
            self.fold::<8, _>(axis, zero, T::cast, T::Sum::add)
        } else {
            self.fold::<1, _>(axis, zero, T::cast, T::Sum::add)
        }
    }

    fn products(&self, axis: Option<usize>) -> Result<Array<T::Sum>> {
        self.fold::<1, _>(axis, T::ONE, T::cast, T::Sum::multiply)
    }

    fn extremes(&self, axis: Option<usize>, what: Extreme) -> Result<Array<T>> {
        if self.count(axis) == 0 && axis.is_none_or(|axis| axis < self.shape().len()) {
            return Err(Error::Empty);
        }
        let a = (self.ptr, self.layout.strides());
        // SAFETY: `out` has the shape of the result, the strides of the lost axes are 0.
        self.reduce(axis, what.start(), |out, strides| unsafe {
            extreme(self.shape(), a, (out, strides), what)
        })
    }

    fn means(&self, axis: Option<usize>) -> Result<Array<T::Mean>> {
        let mut sum = self.fold::<8, _>(axis, T::Mean::default(), T::cast, T::Mean::add)?;
        let n = self.count(axis) as f64;
        for x in sum.as_mut_slice() {
            *x = T::average(*x, n);
        }
        Ok(sum)
    }

    fn variances(&self, axis: Option<usize>, ddof: usize) -> Result<Array<T::Mean>> {
        let mean = self.means(axis)?;
        let square = |x: T, mean: T::Mean| {
            let d = Cast::<T::Mean>::cast(x).subtract(mean);
            d.multiply(d)
        };
        let a = (self.ptr, self.layout.strides());
        // SAFETY: `out` and `mean` have the shape of the result, the strides of the lost axes are 0.
        let mut sum = self.reduce(axis, T::Mean::default(), |out, strides| unsafe {
            let (mean, out) = ((mean.view().ptr, strides), (out, strides));
            let all = usize::MAX; // NumPy sums the squares as a temporary array
            fold::<8, _, _, _>(
                self.shape(),
                a,
                mean,
                out,
                square,
                T::Mean::add,
                usize::MAX,
                all,
            )
        })?;
        let n = self.count(axis).saturating_sub(ddof) as f64;
        for x in sum.as_mut_slice() {
            *x = T::average(*x, n);
        }
        Ok(sum)
    }

    fn norms(&self, axis: Option<usize>) -> Result<Array<T::Mean>> {
        let square = |x: T| {
            let x: T::Mean = x.cast();
            x.multiply(x)
        };
        Ok(self
            .fold::<16, _>(axis, T::Mean::default(), square, T::Mean::add)?
            .sqrt())
    }

    fn positions(&self, axis: usize, what: Extreme) -> Result<Array<usize>> {
        self.check_axis(axis)?;
        if self.shape()[axis] == 0 {
            return Err(Error::Empty);
        }
        let mut shape = self.shape().to_vec();
        shape[axis] = 1;
        // SAFETY: `out` has one element along `axis`, which is not empty.
        let out = unsafe {
            Array::build(&shape, |out, strides| {
                let a = (self.ptr, self.layout.strides());
                arg(self.shape(), axis, a, (out, strides), what)
            })
        };
        shape.remove(axis);
        Array::from_vec(out.into_vec(), &shape)
    }

    fn position(&self, what: Extreme) -> Option<usize> {
        let flat = self.map(|x| x).into_vec(); // in row-major order
        let n = flat.len();
        let flat = Array::from_vec(flat, &[n]).expect("one axis");
        flat.view().positions(0, what).ok().map(only)
    }

    fn nan_sums(&self, axis: Option<usize>) -> Result<Array<T::Sum>> {
        if !T::FLOAT {
            return self.sums(axis);
        }
        let zero = T::Sum::default();
        self.fold::<8, _>(
            axis,
            zero,
            |x: T| if x.is_nan() { zero } else { x.cast() },
            T::Sum::add,
        )
    }

    fn nan_products(&self, axis: Option<usize>) -> Result<Array<T::Sum>> {
        if !T::FLOAT {
            return self.products(axis);
        }
        self.fold::<1, _>(
            axis,
            T::ONE,
            |x: T| if x.is_nan() { T::ONE } else { x.cast() },
            T::Sum::multiply,
        )
    }

    fn nan_extremes(&self, axis: Option<usize>, what: Extreme) -> Result<Array<T>> {
        if !T::FLOAT {
            return self.extremes(axis, what);
        }
        if self.count(axis) == 0 && axis.is_none_or(|axis| axis < self.shape().len()) {
            return Err(Error::Empty);
        }
        let a = (self.ptr, self.layout.strides());
        // SAFETY: `out` has the shape of the result, the strides of the lost axes are 0.
        self.reduce(axis, what.nan_start(), |out, strides| unsafe {
            nan_extreme(self.shape(), a, (out, strides), what)
        })
    }

    fn nan_mean_parts(&self, axis: Option<usize>) -> Result<Array<(T::Mean, usize)>> {
        self.fold::<8, _>(
            axis,
            (T::Mean::default(), 0usize),
            |x: T| {
                if T::FLOAT && x.is_nan() {
                    (T::Mean::default(), 0)
                } else {
                    (x.cast(), 1)
                }
            },
            |(s1, c1), (s2, c2)| (s1.add(s2), c1 + c2),
        )
    }

    fn nan_means(&self, axis: Option<usize>) -> Result<Array<T::Mean>> {
        if !T::FLOAT {
            return self.means(axis);
        }
        let parts = self.nan_mean_parts(axis)?;
        let data = parts
            .as_slice()
            .iter()
            .map(|&(sum, count)| T::average(sum, count as f64))
            .collect();
        Array::from_vec(data, parts.shape())
    }

    fn nan_variances(&self, axis: Option<usize>, ddof: usize) -> Result<Array<T::Mean>> {
        if !T::FLOAT {
            return self.variances(axis, ddof);
        }
        let parts = self.nan_mean_parts(axis)?;
        let means_data: Vec<T::Mean> = parts
            .as_slice()
            .iter()
            .map(|&(sum, count)| T::average(sum, count as f64))
            .collect();
        let means = Array::from_vec(means_data, parts.shape())?;
        let square = |x: T, mean: T::Mean| {
            if x.is_nan() {
                T::Mean::default()
            } else {
                let d = Cast::<T::Mean>::cast(x).subtract(mean);
                d.multiply(d)
            }
        };
        let a = (self.ptr, self.layout.strides());
        // SAFETY: `out` and `means` have the shape of the result, the strides of the lost axes are 0.
        let mut sum = self.reduce(axis, T::Mean::default(), |out, strides| unsafe {
            let (mean, out) = ((means.view().ptr, strides), (out, strides));
            fold::<8, _, _, _>(
                self.shape(),
                a,
                mean,
                out,
                square,
                T::Mean::add,
                usize::MAX,
                usize::MAX,
            )
        })?;
        for (x, &(_, count)) in sum.as_mut_slice().iter_mut().zip(parts.as_slice()) {
            *x = if count <= ddof {
                T::Mean::from_f64(f64::NAN)
            } else {
                T::average(*x, (count - ddof) as f64)
            };
        }
        Ok(sum)
    }

    fn nan_positions(&self, axis: usize, what: Extreme) -> Result<Array<usize>> {
        if !T::FLOAT {
            return self.positions(axis, what);
        }
        self.check_axis(axis)?;
        if self.shape()[axis] == 0 {
            return Err(Error::Empty);
        }
        let mut shape = self.shape().to_vec();
        shape[axis] = 1;
        let mut ok = true;
        // SAFETY: `out` has one element along `axis`, which is not empty.
        let out = unsafe {
            Array::build(&shape, |out, strides| {
                let a = (self.ptr, self.layout.strides());
                ok = nan_arg(self.shape(), axis, a, (out, strides), what);
            })
        };
        if !ok {
            return Err(Error::Empty);
        }
        shape.remove(axis);
        Array::from_vec(out.into_vec(), &shape)
    }

    fn nan_position(&self, what: Extreme) -> Option<usize> {
        let flat = self.map(|x| x).into_vec(); // in row-major order
        let n = flat.len();
        let flat = Array::from_vec(flat, &[n]).expect("one axis");
        flat.view().nan_positions(0, what).ok().map(only)
    }
}

impl<T: Number + Reduce> View<'_, T> {
    fn ptps(&self, axis: Option<usize>) -> Result<Array<T>> {
        let mut max = self.extremes(axis, Extreme::Largest)?;
        let min = self.extremes(axis, Extreme::Smallest)?;
        for (hi, lo) in max.as_mut_slice().iter_mut().zip(min.as_slice()) {
            *hi = hi.subtract(*lo);
        }
        Ok(max)
    }

    /// Peak-to-peak (`max - min`) over all elements. `None` if the array is empty.
    ///
    /// ```
    /// # use numers::Array;
    /// let a = Array::from_vec(vec![4_u8, 10, 2, 7], &[2, 2])?;
    /// assert_eq!(a.ptp(), Some(8));
    /// assert_eq!(a.ptp_axis(1)?.as_slice(), &[6, 5]);
    /// # Ok::<(), numers::Error>(())
    /// ```
    pub fn ptp(&self) -> Option<T> {
        self.ptps(None).ok().map(only)
    }

    /// Peak-to-peak (`max - min`) along an axis, which disappears.
    pub fn ptp_axis(&self, axis: usize) -> Result<Array<T>> {
        self.ptps(Some(axis))
    }
}

impl<T: Number + Reduce> Array<T> {
    /// Peak-to-peak (`max - min`) over all elements. `None` if the array is empty.
    pub fn ptp(&self) -> Option<T> {
        self.view().ptp()
    }

    /// Peak-to-peak (`max - min`) along an axis, which disappears.
    pub fn ptp_axis(&self, axis: usize) -> Result<Array<T>> {
        self.view().ptp_axis(axis)
    }
}

fn only<T: Copy>(a: Array<T>) -> T {
    a.as_slice()[0]
}

macro_rules! reductions {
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

reductions! {
    /// The sum. Integers are summed as `i64` or `u64`, floats pairwise, which keeps the rounding
    /// error small.
    ///
    /// ```
    /// # use numers::Array;
    /// let a = Array::from_vec(vec![100_i8, 100, 100, 1, 2, 3], &[2, 3])?;
    /// assert_eq!(a.sum(), 306);
    /// assert_eq!(a.sum_axis(0)?.as_slice(), &[101, 102, 103]);
    /// assert_eq!(a.sum_axis(1)?.as_slice(), &[300, 6]);
    /// # Ok::<(), numers::Error>(())
    /// ```
    fn sum(self) -> T::Sum { only(self.sums(None).expect("no axis")) }
    /// The sums along an axis, which disappears.
    fn sum_axis(self, axis: usize) -> Result<Array<T::Sum>> { self.sums(Some(axis)) }
    /// The product. Integers are multiplied as `i64` or `u64`.
    fn prod(self) -> T::Sum { only(self.products(None).expect("no axis")) }
    /// The products along an axis, which disappears.
    fn prod_axis(self, axis: usize) -> Result<Array<T::Sum>> { self.products(Some(axis)) }
    /// The largest element, or NaN if there is one. `None` if the array is empty.
    ///
    /// ```
    /// # use numers::Array;
    /// let a = Array::from_vec(vec![3.0, 7.0, 5.0], &[3])?;
    /// assert_eq!((a.max(), a.argmax()), (Some(7.0), Some(1)));
    /// # Ok::<(), numers::Error>(())
    /// ```
    fn max(self) -> Option<T> { self.extremes(None, Extreme::Largest).ok().map(only) }
    /// The largest elements along an axis, which disappears.
    fn max_axis(self, axis: usize) -> Result<Array<T>> {
        self.extremes(Some(axis), Extreme::Largest)
    }
    /// The smallest element, or NaN if there is one. `None` if the array is empty.
    fn min(self) -> Option<T> { self.extremes(None, Extreme::Smallest).ok().map(only) }
    /// The smallest elements along an axis, which disappears.
    fn min_axis(self, axis: usize) -> Result<Array<T>> {
        self.extremes(Some(axis), Extreme::Smallest)
    }
    /// The average; NaN if the array is empty.
    ///
    /// ```
    /// # use numers::Array;
    /// let a = Array::from_vec(vec![1, 2, 3, 4], &[4])?;
    /// assert_eq!((a.mean(), a.var(0), a.std(1)), (2.5, 1.25, (5.0_f64 / 3.0).sqrt()));
    /// # Ok::<(), numers::Error>(())
    /// ```
    fn mean(self) -> T::Mean { only(self.means(None).expect("no axis")) }
    /// The averages along an axis, which disappears.
    fn mean_axis(self, axis: usize) -> Result<Array<T::Mean>> { self.means(Some(axis)) }
    /// The variance. The sum of squares is divided by the number of elements minus `ddof`.
    fn var(self, ddof: usize) -> T::Mean { only(self.variances(None, ddof).expect("no axis")) }
    /// The variances along an axis, which disappears.
    fn var_axis(self, axis: usize, ddof: usize) -> Result<Array<T::Mean>> {
        self.variances(Some(axis), ddof)
    }
    /// The standard deviation, the square root of the variance.
    fn std(self, ddof: usize) -> T::Mean { self.var(ddof).sqrt() }
    /// The standard deviations along an axis, which disappears.
    fn std_axis(self, axis: usize, ddof: usize) -> Result<Array<T::Mean>> {
        Ok(self.var_axis(axis, ddof)?.sqrt())
    }
    /// The root of the sum of the squares, `np.linalg.norm`.
    ///
    /// ```
    /// # use numers::Array;
    /// let a = Array::from_vec(vec![3, 4, 5, 12], &[2, 2])?;
    /// assert_eq!(a.norm_axis(1)?.as_slice(), &[5.0, 13.0]);
    /// assert_eq!(a.norm(), 194.0_f64.sqrt());
    /// # Ok::<(), numers::Error>(())
    /// ```
    fn norm(self) -> T::Mean { only(self.norms(None).expect("no axis")) }
    /// The norms of the vectors along an axis, which disappears.
    fn norm_axis(self, axis: usize) -> Result<Array<T::Mean>> { self.norms(Some(axis)) }
    /// Whether any element differs from zero.
    fn any(self) -> bool {
        // SAFETY: a valid view.
        unsafe { any(self.shape(), (self.ptr, self.layout.strides()), T::truthy) }
    }
    /// Whether any element along an axis differs from zero. The axis disappears.
    fn any_axis(self, axis: usize) -> Result<Array<bool>> {
        self.fold::<1, _>(Some(axis), false, T::truthy, |a, b| a | b)
    }
    /// Whether all elements differ from zero.
    fn all(self) -> bool {
        // SAFETY: a valid view.
        !unsafe { any(self.shape(), (self.ptr, self.layout.strides()), |x: T| !x.truthy()) }
    }
    /// Whether all elements along an axis differ from zero. The axis disappears.
    fn all_axis(self, axis: usize) -> Result<Array<bool>> {
        self.fold::<1, _>(Some(axis), true, T::truthy, |a, b| a & b)
    }
    /// The position of the first largest element, or of the first NaN, in row-major order. `None` if
    /// the array is empty.
    fn argmax(self) -> Option<usize> { self.position(Extreme::Largest) }
    /// The positions of the first largest elements along an axis, which disappears.
    fn argmax_axis(self, axis: usize) -> Result<Array<usize>> { self.positions(axis, Extreme::Largest) }
    /// The position of the first smallest element, or of the first NaN, in row-major order. `None` if
    /// the array is empty.
    fn argmin(self) -> Option<usize> { self.position(Extreme::Smallest) }
    /// The positions of the first smallest elements along an axis, which disappears.
    fn argmin_axis(self, axis: usize) -> Result<Array<usize>> { self.positions(axis, Extreme::Smallest) }
    /// The sum, treating NaNs as zero.
    ///
    /// ```
    /// # use numers::Array;
    /// let a = Array::from_vec(vec![1.0, f64::NAN, 3.0], &[3])?;
    /// assert_eq!(a.nansum(), 4.0);
    /// assert_eq!(a.nanprod(), 3.0);
    /// # Ok::<(), numers::Error>(())
    /// ```
    fn nansum(self) -> T::Sum { only(self.nan_sums(None).expect("no axis")) }
    /// The sums along an axis, treating NaNs as zero. The axis disappears.
    fn nansum_axis(self, axis: usize) -> Result<Array<T::Sum>> { self.nan_sums(Some(axis)) }
    /// The product, treating NaNs as one.
    fn nanprod(self) -> T::Sum { only(self.nan_products(None).expect("no axis")) }
    /// The products along an axis, treating NaNs as one. The axis disappears.
    fn nanprod_axis(self, axis: usize) -> Result<Array<T::Sum>> { self.nan_products(Some(axis)) }
    /// The largest element, ignoring NaNs. `None` if the array is empty; NaN if all elements are NaN.
    ///
    /// ```
    /// # use numers::Array;
    /// let a = Array::from_vec(vec![f64::NAN, 7.0, 2.0, f64::NAN], &[4])?;
    /// assert_eq!((a.nanmax(), a.nanmin(), a.nanargmax(), a.nanargmin()), (Some(7.0), Some(2.0), Some(1), Some(2)));
    /// # Ok::<(), numers::Error>(())
    /// ```
    fn nanmax(self) -> Option<T> { self.nan_extremes(None, Extreme::Largest).ok().map(only) }
    /// The largest non-NaN elements along an axis, which disappears.
    fn nanmax_axis(self, axis: usize) -> Result<Array<T>> {
        self.nan_extremes(Some(axis), Extreme::Largest)
    }
    /// The smallest element, ignoring NaNs. `None` if the array is empty; NaN if all elements are NaN.
    fn nanmin(self) -> Option<T> { self.nan_extremes(None, Extreme::Smallest).ok().map(only) }
    /// The smallest non-NaN elements along an axis, which disappears.
    fn nanmin_axis(self, axis: usize) -> Result<Array<T>> {
        self.nan_extremes(Some(axis), Extreme::Smallest)
    }
    /// The position of the first largest non-NaN element in row-major order. `None` if empty or all-NaN.
    fn nanargmax(self) -> Option<usize> { self.nan_position(Extreme::Largest) }
    /// The positions of the first largest non-NaN elements along an axis.
    fn nanargmax_axis(self, axis: usize) -> Result<Array<usize>> {
        self.nan_positions(axis, Extreme::Largest)
    }
    /// The position of the first smallest non-NaN element in row-major order. `None` if empty or all-NaN.
    fn nanargmin(self) -> Option<usize> { self.nan_position(Extreme::Smallest) }
    /// The positions of the first smallest non-NaN elements along an axis.
    fn nanargmin_axis(self, axis: usize) -> Result<Array<usize>> {
        self.nan_positions(axis, Extreme::Smallest)
    }
    /// The arithmetic mean, ignoring NaNs. NaN if empty or all-NaN.
    ///
    /// ```
    /// # use numers::Array;
    /// let a = Array::from_vec(vec![1.0, f64::NAN, 3.0], &[3])?;
    /// assert_eq!((a.nanmean(), a.nanvar(0), a.nanstd(0)), (2.0, 1.0, 1.0));
    /// # Ok::<(), numers::Error>(())
    /// ```
    fn nanmean(self) -> T::Mean { only(self.nan_means(None).expect("no axis")) }
    /// The arithmetic means along an axis, ignoring NaNs.
    fn nanmean_axis(self, axis: usize) -> Result<Array<T::Mean>> { self.nan_means(Some(axis)) }
    /// The variance, ignoring NaNs. Divided by `valid_count - ddof`.
    fn nanvar(self, ddof: usize) -> T::Mean { only(self.nan_variances(None, ddof).expect("no axis")) }
    /// The variances along an axis, ignoring NaNs.
    fn nanvar_axis(self, axis: usize, ddof: usize) -> Result<Array<T::Mean>> {
        self.nan_variances(Some(axis), ddof)
    }
    /// The standard deviation, ignoring NaNs.
    fn nanstd(self, ddof: usize) -> T::Mean { self.nanvar(ddof).sqrt() }
    /// The standard deviations along an axis, ignoring NaNs.
    fn nanstd_axis(self, axis: usize, ddof: usize) -> Result<Array<T::Mean>> {
        Ok(self.nanvar_axis(axis, ddof)?.sqrt())
    }
    /// The arithmetic mean (unweighted average), matching [`Self::mean`].
    fn average(self) -> T::Mean { self.mean() }
    /// The arithmetic means along an axis (unweighted average).
    fn average_axis(self, axis: usize) -> Result<Array<T::Mean>> { self.mean_axis(axis) }
}

/// The weighted average of `a` and the sum of the weights, over all elements or along `axis`.
///
/// When `weights` is `None`, every element has weight `1.0`.
/// If `weights` is 1-D while `a` has more dimensions, `axis` must be `Some(ax)` with
/// `weights.len() == a.shape()[ax]`.
/// Returns [`Error::Empty`] if the array is empty or any weight sum is zero.
///
/// ```
/// # use numers::{Array, average};
/// let a = Array::from_vec(vec![1.0, 2.0, 3.0, 4.0], &[2, 2])?;
/// let w = Array::from_vec(vec![1.0, 3.0], &[2])?;
/// let (avg, sum) = average(&a, Some(&w), Some(1))?;
/// assert_eq!(avg.as_slice(), &[1.75, 3.75]);
/// assert_eq!(sum.as_slice(), &[4.0, 4.0]);
/// # Ok::<(), numers::Error>(())
/// ```
pub fn average<T: Reduce, W: Reduce>(
    a: &impl AsView<T>,
    weights: Option<&impl AsView<W>>,
    axis: Option<usize>,
) -> Result<(Array<f64>, Array<f64>)> {
    let a = a.as_view();
    if let Some(ax) = axis {
        a.check_axis(ax)?;
    }
    let count = a.count(axis);
    if count == 0 {
        return Err(Error::Empty);
    }
    let Some(w) = weights else {
        let mean = match axis {
            Some(ax) => a.mean_axis(ax)?,
            None => Array::from_vec(vec![a.mean()], &[])?,
        };
        let avg = mean.map(|x| x.cast());
        let sum = Array::full(avg.shape(), count as f64)?;
        return Ok((avg, sum));
    };
    let w = w.as_view();
    let ndim = a.shape().len();
    let mut w_strides = [0isize; MAX_NDIM];
    if w.shape() == a.shape() {
        w_strides[..ndim].copy_from_slice(w.layout.strides());
    } else if w.shape().len() == 1 {
        let ax = match axis {
            Some(ax) => ax,
            None if ndim == 1 => 0,
            None => return Err(Error::ShapeMismatch),
        };
        if w.shape()[0] != a.shape()[ax] {
            return Err(Error::ShapeMismatch);
        }
        w_strides[ax] = w.layout.strides()[0];
    } else {
        return Err(Error::ShapeMismatch);
    }
    let w_strides = &w_strides[..ndim];
    let a_strides = a.layout.strides();
    let zeros = [0isize; MAX_NDIM];
    let mut num = a.reduce(axis, 0.0_f64, |out, strides| unsafe {
        fold::<8, T, W, f64>(
            a.shape(),
            (a.ptr, a_strides),
            (w.ptr, w_strides),
            (out, strides),
            |x, y| Cast::<f64>::cast(x) * Cast::<f64>::cast(y),
            |x, y| x + y,
            usize::MAX,
            NUMPY_BUFFER,
        )
    })?;
    let den = a.reduce(axis, 0.0_f64, |out, strides| unsafe {
        fold::<8, W, (), f64>(
            a.shape(),
            (w.ptr, w_strides),
            (&(), &zeros[..ndim]),
            (out, strides),
            |y, _| Cast::<f64>::cast(y),
            |x, y| x + y,
            usize::MAX,
            NUMPY_BUFFER,
        )
    })?;
    if den.as_slice().contains(&0.0) {
        return Err(Error::Empty);
    }
    for (n, &d) in num.as_mut_slice().iter_mut().zip(den.as_slice()) {
        *n /= d;
    }
    Ok((num, den))
}
