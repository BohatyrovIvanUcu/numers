//! Loops over strided memory.

use crate::error::{Error, Result};
use crate::layout::MAX_NDIM;

/// The shape that both shapes broadcast to, padded with ones, and its number of dimensions.
pub fn broadcast_shape(a: &[usize], b: &[usize]) -> Result<([usize; MAX_NDIM], usize)> {
    let ndim = a.len().max(b.len());
    if ndim > MAX_NDIM {
        return Err(Error::TooManyDims(ndim));
    }
    let mut shape = [1; MAX_NDIM];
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
    Ok((shape, ndim))
}

/// Strides that walk an array of shape `from` as if it had shape `to`.
pub fn broadcast_strides(
    from: &[usize],
    strides: &[isize],
    to: &[usize],
) -> Result<[isize; MAX_NDIM]> {
    if to.len() > MAX_NDIM {
        return Err(Error::TooManyDims(to.len()));
    }
    let lead = to
        .len()
        .checked_sub(from.len())
        .ok_or(Error::ShapeMismatch)?;
    let mut out = [0; MAX_NDIM];
    for i in 0..from.len() {
        if from[i] == 1 {
            continue; // one element repeats; its stride means nothing
        }
        if from[i] != to[lead + i] {
            return Err(Error::ShapeMismatch);
        }
        out[lead + i] = strides[i];
    }
    Ok(out)
}

/// The axes from outermost to innermost, in the order that walks memory best.
///
/// This is NumPy's "K" order, so it also tells which layout NumPy would give the result.
pub fn axis_order(ndim: usize, strides: &[&[isize]]) -> [usize; MAX_NDIM] {
    // `order` is built innermost first and reversed at the end.
    let mut order = [0; MAX_NDIM];
    for (i, axis) in order[..ndim].iter_mut().enumerate() {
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
    order[..ndim].reverse();
    order
}

/// Calls `run(offsets, len, steps)` for straight runs of elements that together cover `shape`.
///
/// `strides` has one entry per array, the first decides ties in the order of the axes.
#[inline]
pub(crate) fn walk<const N: usize>(
    shape: &[usize],
    strides: [&[isize]; N],
    run: impl FnMut([isize; N], usize, [isize; N]),
) {
    if let Some(plan) = Plan::new(shape, strides) {
        plan.range(0, plan.len(), run);
    }
}

/// Broadcasts `arrays` together and walks straight runs with element offsets and steps.
pub(crate) fn walk_broadcast<const N: usize>(
    arrays: [&crate::Array; N],
    run: impl FnMut([isize; N], usize, [isize; N]),
) -> Result<crate::layout::Dims> {
    let shapes: [&[usize]; N] = std::array::from_fn(|i| arrays[i].shape());
    let shape = crate::layout::broadcast_many(&shapes)?;
    let mut b_strides: [crate::layout::Strides; N] =
        std::array::from_fn(|_| crate::layout::Strides::empty());
    for i in 0..N {
        b_strides[i] = crate::layout::broadcast_strides(
            arrays[i].shape(),
            &arrays[i].element_strides(),
            &shape,
        )?;
    }
    let stride_slices: [&[isize]; N] = std::array::from_fn(|i| b_strides[i].as_slice());
    walk(&shape, stride_slices, run);
    Ok(shape)
}

/// Dynamic-arity broadcasted walk over `&[&Array]`, yielding element offsets and steps per run.
pub(crate) fn walk_many(
    arrays: &[&crate::Array],
    mut run: impl FnMut(&[isize], usize, &[isize]),
) -> Result<crate::layout::Dims> {
    if arrays.is_empty() {
        return Err(Error::Empty);
    }
    let shapes: Vec<&[usize]> = arrays.iter().map(|a| a.shape()).collect();
    let shape = crate::layout::broadcast_many(&shapes)?;
    if shape.contains(&0) {
        return Ok(shape);
    }
    let k_len = arrays.len();
    let ndim = shape.len();
    if ndim == 0 {
        let zeros = vec![0isize; k_len];
        run(&zeros, 1, &zeros);
        return Ok(shape);
    }

    let mut used = Vec::with_capacity(k_len);
    for a in arrays {
        let mut s = crate::layout::broadcast_strides(a.shape(), &a.element_strides(), &shape)?;
        for (ax, &d) in shape.iter().enumerate() {
            if d == 1 {
                s[ax] = 0;
            }
        }
        used.push(s);
    }
    let used_refs: Vec<&[isize]> = used.iter().map(|s| s.as_slice()).collect();
    let order = crate::layout::axis_order(ndim, &used_refs)?;

    let mut dims: Vec<usize> = Vec::new();
    let mut steps: Vec<isize> = Vec::new();
    for &axis in order.iter() {
        let len = shape[axis];
        if len == 1 {
            continue;
        }
        let n = dims.len();
        let merge = n > 0
            && (0..k_len).all(|j| {
                let prev = steps[(n - 1) * k_len + j];
                used[j][axis].checked_mul(len as isize) == Some(prev)
            });
        if merge {
            dims[n - 1] *= len;
            let base = (n - 1) * k_len;
            for j in 0..k_len {
                steps[base + j] = used[j][axis];
            }
        } else {
            dims.push(len);
            for s in &used {
                steps.push(s[axis]);
            }
        }
    }
    if dims.is_empty() {
        dims.push(1);
        steps.resize(k_len, 0);
    }

    let inner = dims.len() - 1;
    let step_inner = &steps[inner * k_len..(inner + 1) * k_len];
    let mut index = vec![0usize; dims.len()];
    let mut at = vec![0isize; k_len];
    loop {
        run(&at, dims[inner], step_inner);
        if inner == 0 {
            break;
        }
        let mut axis = inner;
        let done = loop {
            axis -= 1;
            index[axis] += 1;
            let base = axis * k_len;
            for j in 0..k_len {
                at[j] += steps[base + j];
            }
            if index[axis] < dims[axis] {
                break false;
            }
            for j in 0..k_len {
                at[j] -= steps[base + j] * dims[axis] as isize;
            }
            index[axis] = 0;
            if axis == 0 {
                break true;
            }
        };
        if done {
            break;
        }
    }
    Ok(shape)
}

/// Elements per thread, at least: fewer take longer to hand over than to compute.
const GRAIN: usize = 1 << 16;

/// [`walk`], with pieces of large arrays on several threads, unless the first array, which is
/// written, has the same element in several places.
///
/// # Safety
/// `run` may be called from several threads at once, for different elements.
#[inline]
pub(crate) unsafe fn walk_par<const N: usize>(
    shape: &[usize],
    strides: [&[isize]; N],
    run: impl Fn([isize; N], usize, [isize; N]),
) {
    // SAFETY: as the caller promises.
    unsafe { walk_par_outs(shape, strides, 1, run) }
}

/// [`walk`], splitting large arrays across threads unless any of the first `outs` arrays has
/// repeated elements.
///
/// # Safety
/// `run` may be called from several threads at once, for different elements.
#[inline]
pub(crate) unsafe fn walk_par_outs<const N: usize>(
    shape: &[usize],
    strides: [&[isize]; N],
    outs: usize,
    run: impl Fn([isize; N], usize, [isize; N]),
) {
    let Some(plan) = Plan::new(shape, strides) else {
        return;
    };
    let n = plan.len();
    if (0..=plan.inner).any(|axis| plan.dims[axis] > 1 && plan.steps[axis][..outs].contains(&0)) {
        return plan.range(0, n, run);
    }
    // SAFETY: as the caller promises.
    unsafe { crate::kernels::par::pieces(n, GRAIN, |from, to| plan.range(from, to, &run)) };
}

/// The axes of a walk, outermost first: in the order that walks memory best, without those of
/// length 1, and with neighbours that are contiguous in memory merged.
pub(crate) struct Plan<const N: usize> {
    pub(crate) dims: [usize; MAX_NDIM],
    steps: [[isize; N]; MAX_NDIM],
    /// The last axis, which runs are along.
    pub(crate) inner: usize,
}

impl<const N: usize> Plan<N> {
    pub(crate) fn new(shape: &[usize], strides: [&[isize]; N]) -> Option<Self> {
        if shape.contains(&0) {
            return None;
        }
        // The stride of an axis of length 1 means nothing and must not influence the order.
        let mut used = [[0; MAX_NDIM]; N];
        for (used, s) in used.iter_mut().zip(strides) {
            for i in (0..shape.len()).filter(|&i| shape[i] != 1) {
                used[i] = s[i];
            }
        }
        let strides = used.each_ref().map(|s| &s[..shape.len()]);
        let mut dims = [1usize; MAX_NDIM];
        let mut steps = [[0isize; N]; MAX_NDIM];
        let mut n = 0;
        for &axis in &axis_order(shape.len(), &strides)[..shape.len()] {
            let (len, step) = (shape[axis], strides.map(|s| s[axis]));
            if len == 1 {
                continue;
            }
            if n > 0 && (0..N).all(|k| steps[n - 1][k] == step[k] * len as isize) {
                dims[n - 1] *= len;
                steps[n - 1] = step;
            } else {
                dims[n] = len;
                steps[n] = step;
                n += 1;
            }
        }
        let inner = n.saturating_sub(1);
        Some(Plan { dims, steps, inner })
    }

    pub(crate) fn len(&self) -> usize {
        self.dims[..=self.inner].iter().product()
    }

    /// Calls `run` for the elements from number `from` to before `to`, in the order of the walk.
    pub(crate) fn range(
        &self,
        from: usize,
        to: usize,
        mut run: impl FnMut([isize; N], usize, [isize; N]),
    ) {
        let (dims, steps, inner) = (&self.dims, &self.steps, self.inner);
        let mut index = [0usize; MAX_NDIM];
        let mut at = [0isize; N];
        let mut rest = from;
        for axis in (0..=inner).rev() {
            index[axis] = rest % dims[axis];
            rest /= dims[axis];
            for k in 0..N {
                at[k] += steps[axis][k] * index[axis] as isize;
            }
        }
        let mut left = to - from;
        while left > 0 {
            let len = (dims[inner] - index[inner]).min(left);
            run(at, len, steps[inner]);
            left -= len;
            if left == 0 {
                return;
            }
            for k in 0..N {
                at[k] -= steps[inner][k] * index[inner] as isize;
            }
            index[inner] = 0;
            // The next row: there is one, as elements are left.
            let mut axis = inner;
            loop {
                axis -= 1;
                index[axis] += 1;
                for k in 0..N {
                    at[k] += steps[axis][k];
                }
                if index[axis] < dims[axis] {
                    break;
                }
                for k in 0..N {
                    at[k] -= steps[axis][k] * dims[axis] as isize;
                }
                index[axis] = 0;
            }
        }
    }
}

/// Calls `run(index, offsets)` for the start of every row along the last axis, in row-major order.
/// `index` is the position on all axes but the last.
pub fn lines<const N: usize>(
    shape: &[usize],
    strides: [&[isize]; N],
    mut run: impl FnMut(&[usize], [isize; N]),
) {
    if shape.contains(&0) {
        return;
    }
    let outer = shape.len().saturating_sub(1);
    let (mut index, mut at) = ([0; MAX_NDIM], [0; N]);
    loop {
        run(&index[..outer], at);
        let mut axis = outer;
        loop {
            if axis == 0 {
                return;
            }
            axis -= 1;
            index[axis] += 1;
            let wraps = index[axis] == shape[axis];
            for k in 0..N {
                let back = if wraps { shape[axis] as isize } else { 0 };
                at[k] += strides[k][axis] * (1 - back);
            }
            if !wraps {
                break;
            }
            index[axis] = 0;
        }
    }
}

/// The vector instructions the loops are compiled for. Every level gives the same results, only
/// faster: the compiler never fuses `a * b + c` by itself, only `mul_add` does.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Level {
    Generic,
    /// AVX2 and FMA, x86-64-v3.
    Avx2,
    /// AVX-512 F, CD, BW, DQ and VL on top, x86-64-v4.
    Avx512,
}

/// The best level the processor has, or a lower one that `NUMERS_CPU` (`generic`, `avx2`) asks
/// for, to test the others.
pub(crate) fn level() -> Level {
    static LEVEL: std::sync::OnceLock<Level> = std::sync::OnceLock::new();
    *LEVEL.get_or_init(|| {
        let cap = match std::env::var("NUMERS_CPU").as_deref() {
            Ok("generic") => Level::Generic,
            Ok("avx2") => Level::Avx2,
            _ => Level::Avx512,
        };
        #[cfg(target_arch = "x86_64")]
        {
            use std::arch::is_x86_feature_detected as has;
            let avx2 = has!("avx2") && has!("fma");
            let avx512 = avx2
                && has!("avx512f")
                && has!("avx512cd")
                && has!("avx512bw")
                && has!("avx512dq")
                && has!("avx512vl");
            let best = match (avx512, avx2) {
                (true, _) => Level::Avx512,
                (_, true) => Level::Avx2,
                _ => Level::Generic,
            };
            return best.min(cap);
        }
        #[allow(unreachable_code)]
        {
            let _ = cap;
            Level::Generic
        }
    })
}

/// Runs `f`, compiled for [`level`]. `f` must be `#[inline(always)]`, so that it becomes part of
/// the function with the target features.
#[inline(always)]
pub(crate) fn simd<R>(f: impl FnOnce() -> R) -> R {
    #[cfg(target_arch = "x86_64")]
    match level() {
        // SAFETY: the processor has what the level needs.
        Level::Avx512 => return unsafe { avx512(f) },
        Level::Avx2 => return unsafe { avx2(f) },
        Level::Generic => {}
    }
    f()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn avx2<R>(f: impl FnOnce() -> R) -> R {
    f()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512cd,avx512bw,avx512dq,avx512vl,avx2,fma")]
unsafe fn avx512<R>(f: impl FnOnce() -> R) -> R {
    f()
}

/// Writes `f(a)` to `out` for every element. Strides count elements.
///
/// # Safety
/// All strides must have the length of `shape`. Every element they reach must be aligned and valid
/// for reads (`a`) or writes (`out`, which may be uninitialized). `out` must not overlap `a`, except
/// that it may be the very same elements of the same size, visited in the same order. Large arrays
/// are split between threads, so no element of `out` may be visited twice.
#[inline]
pub unsafe fn unary<A: Copy, O>(
    shape: &[usize],
    a: (*const A, &[isize]),
    out: (*mut O, &[isize]),
    f: impl Fn(A) -> O + Sync,
) {
    // SAFETY: the caller's promises; `f` is `Sync`.
    unsafe {
        walk_par(shape, [out.1, a.1], |at, len, step| {
            let (o, a) = (out.0.offset(at[0]), a.0.offset(at[1]));
            simd(
                #[inline(always)]
                || unary_run(o, a, len, step, &f),
            )
        })
    }
}

#[inline(always)]
unsafe fn unary_run<A: Copy, O>(
    o: *mut O,
    a: *const A,
    len: usize,
    step: [isize; 2],
    f: &impl Fn(A) -> O,
) {
    unsafe {
        match step {
            // In place: one pointer, so that the compiler sees that nothing else overlaps.
            [1, 1] if o.cast_const().cast() == a => {
                for i in 0..len {
                    let p = o.add(i);
                    p.write((*f)(p.cast::<A>().read()));
                }
            }
            [1, 1] => {
                for i in 0..len {
                    o.add(i).write((*f)(*a.add(i)));
                }
            }
            [so, sa] => {
                for i in 0..len as isize {
                    o.offset(i * so).write((*f)(*a.offset(i * sa)));
                }
            }
        }
    }
}

/// Writes `f(a, b)` to `out` for every element. Strides count elements.
///
/// # Safety
/// As for [`unary`], for both inputs.
#[inline]
pub unsafe fn binary<A: Copy, B: Copy, O>(
    shape: &[usize],
    a: (*const A, &[isize]),
    b: (*const B, &[isize]),
    out: (*mut O, &[isize]),
    f: impl Fn(A, B) -> O + Sync,
) {
    // SAFETY: the caller's promises; `f` is `Sync`.
    unsafe {
        walk_par(shape, [out.1, a.1, b.1], |at, len, step| {
            let (o, a, b) = (out.0.offset(at[0]), a.0.offset(at[1]), b.0.offset(at[2]));
            simd(
                #[inline(always)]
                || binary_run(o, a, b, len, step, &f),
            )
        })
    }
}

#[inline(always)]
unsafe fn binary_run<A: Copy, B: Copy, O>(
    o: *mut O,
    a: *const A,
    b: *const B,
    len: usize,
    step: [isize; 3],
    f: &impl Fn(A, B) -> O,
) {
    unsafe {
        match step {
            [1, 1, 1] if o.cast_const().cast() == a => {
                for i in 0..len {
                    let p = o.add(i);
                    p.write((*f)(p.cast::<A>().read(), *b.add(i)));
                }
            }
            [1, 1, 0] if o.cast_const().cast() == a => {
                let y = *b;
                for i in 0..len {
                    let p = o.add(i);
                    p.write((*f)(p.cast::<A>().read(), y));
                }
            }
            [1, 1, 1] => {
                for i in 0..len {
                    o.add(i).write((*f)(*a.add(i), *b.add(i)));
                }
            }
            [1, 0, 1] => {
                let x = *a;
                for i in 0..len {
                    o.add(i).write((*f)(x, *b.add(i)));
                }
            }
            [1, 1, 0] => {
                let y = *b;
                for i in 0..len {
                    o.add(i).write((*f)(*a.add(i), y));
                }
            }
            [so, sa, sb] => {
                for i in 0..len as isize {
                    o.offset(i * so)
                        .write((*f)(*a.offset(i * sa), *b.offset(i * sb)));
                }
            }
        }
    }
}

/// Writes `f(a, b, c)` to `out` for every element. Strides count elements.
///
/// # Safety
/// As for [`unary`], for all inputs.
#[inline]
pub unsafe fn ternary<A: Copy, B: Copy, C: Copy, O>(
    shape: &[usize],
    a: (*const A, &[isize]),
    b: (*const B, &[isize]),
    c: (*const C, &[isize]),
    out: (*mut O, &[isize]),
    f: impl Fn(A, B, C) -> O + Sync,
) {
    // SAFETY: the caller's promises; `f` is `Sync`.
    unsafe {
        walk_par(shape, [out.1, a.1, b.1, c.1], |at, len, step| {
            let inputs = (a.0.offset(at[1]), b.0.offset(at[2]), c.0.offset(at[3]));
            let o = out.0.offset(at[0]);
            simd(
                #[inline(always)]
                || ternary_run(o, inputs, len, step, &f),
            )
        })
    }
}

#[inline(always)]
unsafe fn ternary_run<A: Copy, B: Copy, C: Copy, O>(
    o: *mut O,
    (a, b, c): (*const A, *const B, *const C),
    len: usize,
    step: [isize; 4],
    f: &impl Fn(A, B, C) -> O,
) {
    // One loop, compiled for each common combination of strides.
    macro_rules! run {
        ($so:expr, $sa:expr, $sb:expr, $sc:expr) => {
            for i in 0..len as isize {
                unsafe {
                    let x = (*f)(*a.offset(i * $sa), *b.offset(i * $sb), *c.offset(i * $sc));
                    o.offset(i * $so).write(x);
                }
            }
        };
    }
    match step {
        [1, 1, 1, 1] => run!(1, 1, 1, 1),
        [1, 1, 1, 0] => run!(1, 1, 1, 0),
        [1, 1, 0, 1] => run!(1, 1, 0, 1),
        [1, 1, 0, 0] => run!(1, 1, 0, 0),
        [so, sa, sb, sc] => run!(so, sa, sb, sc),
    }
}

/// Writes both fields of `f(a)` to `out1` and `out2` for every element. Strides count elements.
///
/// # Safety
/// As for [`unary`], for both outputs.
#[inline]
pub unsafe fn unary2<A: Copy, O1, O2>(
    shape: &[usize],
    a: (*const A, &[isize]),
    out1: (*mut O1, &[isize]),
    out2: (*mut O2, &[isize]),
    f: impl Fn(A) -> (O1, O2) + Sync,
) {
    // SAFETY: the caller's promises; `f` is `Sync`.
    unsafe {
        walk_par_outs(shape, [out1.1, out2.1, a.1], 2, |at, len, step| {
            let (o1, o2, a) = (
                out1.0.offset(at[0]),
                out2.0.offset(at[1]),
                a.0.offset(at[2]),
            );
            simd(
                #[inline(always)]
                || unary2_run(o1, o2, a, len, step, &f),
            )
        })
    }
}

#[inline(always)]
unsafe fn unary2_run<A: Copy, O1, O2>(
    o1: *mut O1,
    o2: *mut O2,
    a: *const A,
    len: usize,
    step: [isize; 3],
    f: &impl Fn(A) -> (O1, O2),
) {
    macro_rules! run {
        ($so1:expr, $so2:expr, $sa:expr) => {
            for i in 0..len as isize {
                unsafe {
                    let x = *a.offset(i * $sa);
                    let (y1, y2) = (*f)(x);
                    o1.offset(i * $so1).write(y1);
                    o2.offset(i * $so2).write(y2);
                }
            }
        };
    }
    match step {
        [1, 1, 1] => run!(1, 1, 1),
        [so1, so2, sa] => run!(so1, so2, sa),
    }
}

/// Writes both fields of `f(a, b)` to `out1` and `out2` for every element. Strides count elements.
///
/// # Safety
/// As for [`binary`], for both outputs.
#[inline]
pub unsafe fn binary2<A: Copy, B: Copy, O1, O2>(
    shape: &[usize],
    a: (*const A, &[isize]),
    b: (*const B, &[isize]),
    out1: (*mut O1, &[isize]),
    out2: (*mut O2, &[isize]),
    f: impl Fn(A, B) -> (O1, O2) + Sync,
) {
    // SAFETY: the caller's promises; `f` is `Sync`.
    unsafe {
        walk_par_outs(shape, [out1.1, out2.1, a.1, b.1], 2, |at, len, step| {
            let (o1, o2) = (out1.0.offset(at[0]), out2.0.offset(at[1]));
            let (a, b) = (a.0.offset(at[2]), b.0.offset(at[3]));
            simd(
                #[inline(always)]
                || binary2_run(o1, o2, a, b, len, step, &f),
            )
        })
    }
}

#[inline(always)]
unsafe fn binary2_run<A: Copy, B: Copy, O1, O2>(
    o1: *mut O1,
    o2: *mut O2,
    a: *const A,
    b: *const B,
    len: usize,
    step: [isize; 4],
    f: &impl Fn(A, B) -> (O1, O2),
) {
    macro_rules! run {
        ($so1:expr, $so2:expr, $sa:expr, $sb:expr) => {
            for i in 0..len as isize {
                unsafe {
                    let (x, y) = (*a.offset(i * $sa), *b.offset(i * $sb));
                    let (z1, z2) = (*f)(x, y);
                    o1.offset(i * $so1).write(z1);
                    o2.offset(i * $so2).write(z2);
                }
            }
        };
    }
    match step {
        [1, 1, 1, 1] => run!(1, 1, 1, 1),
        [1, 1, 1, 0] => run!(1, 1, 1, 0),
        [1, 1, 0, 1] => run!(1, 1, 0, 1),
        [so1, so2, sa, sb] => run!(so1, so2, sa, sb),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Array, DType, MAX_NDIM, Order, Scalar};

    #[test]
    fn walk_broadcast_and_many_handle_broadcast_negative_and_high_dims() {
        let a = Array::from_vec(vec![1i32, 2, 3], &[3, 1]).unwrap();
        let b = Array::from_vec(vec![10i32, 20, 30, 40], &[4])
            .unwrap()
            .slice(0, 3, -1, 4)
            .unwrap();
        let pa = a.as_ptr().cast::<i32>();
        let pb = b.as_ptr().cast::<i32>();
        let mut sum_broadcast = 0i32;
        let shape = walk_broadcast([&a, &b], |at, len, step| {
            for i in 0..len as isize {
                // SAFETY: `walk_broadcast` yields valid element offsets for `a` and `b`.
                unsafe {
                    sum_broadcast +=
                        *pa.offset(at[0] + i * step[0]) + *pb.offset(at[1] + i * step[1]);
                }
            }
        })
        .unwrap();
        assert_eq!(&*shape, &[3, 4]);
        assert_eq!(sum_broadcast, 4 * (1 + 2 + 3) + 3 * (10 + 20 + 30 + 40));

        let c = Array::from_scalar(Scalar::I32(100)).unwrap();
        let pc = c.as_ptr().cast::<i32>();
        let mut count = 0usize;
        let mut sum_many = 0i32;
        walk_many(&[&a, &b, &c], |at, len, step| {
            count += len;
            for i in 0..len as isize {
                // SAFETY: `walk_many` yields valid element offsets for `[a, b, c]`.
                unsafe {
                    sum_many += *pa.offset(at[0] + i * step[0])
                        + *pb.offset(at[1] + i * step[1])
                        + *pc.offset(at[2] + i * step[2]);
                }
            }
        })
        .unwrap();
        assert_eq!(count, 12);
        assert_eq!(sum_many, sum_broadcast + 1200);

        let a64 = Array::ones(DType::I32, &[1; MAX_NDIM], Order::C).unwrap();
        let mut visited64 = 0usize;
        let shape64 = walk_many(&[&a64], |_, len, _| visited64 += len).unwrap();
        assert_eq!(shape64.len(), MAX_NDIM);
        assert_eq!(visited64, 1);

        let mut shape10 = [1usize; 10];
        shape10[0] = 2;
        shape10[9] = 3;
        let a10 = Array::ones(DType::I32, &shape10, Order::C).unwrap();
        let mut visited10 = 0usize;
        walk_many(&[&a10], |_, len, _| visited10 += len).unwrap();
        assert_eq!(visited10, 6);
    }
}
