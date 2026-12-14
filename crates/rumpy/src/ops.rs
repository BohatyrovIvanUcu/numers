use std::ops::Add;

use crate::{Array, Error, MAX_NDIM, Result, View, ViewMut};

mod sealed {
    pub trait Sealed {}
}

/// A type that arrays can hold and compute with.
pub trait Element: sealed::Sealed + Copy + Default + Send + Sync + 'static {
    /// NumPy's addition: integers wrap around, `bool` is a logical or.
    fn add(self, other: Self) -> Self;
}

macro_rules! element {
    ($($t:ty: $add:expr;)*) => {$(
        impl sealed::Sealed for $t {}
        impl Element for $t {
            #[inline(always)]
            fn add(self, other: Self) -> Self {
                let f: fn($t, $t) -> $t = $add;
                f(self, other)
            }
        }
    )*};
}

element! {
    bool: |a, b| a | b;
    i8: i8::wrapping_add; i16: i16::wrapping_add; i32: i32::wrapping_add; i64: i64::wrapping_add;
    u8: u8::wrapping_add; u16: u16::wrapping_add; u32: u32::wrapping_add; u64: u64::wrapping_add;
    f32: |a, b| a + b; f64: |a, b| a + b;
}

/// A NumPy `bool`. Unlike in Rust, any non-zero byte means true.
#[derive(Clone, Copy, Default)]
#[repr(transparent)]
pub struct RawBool(pub u8);

impl sealed::Sealed for RawBool {}
impl Element for RawBool {
    #[inline(always)]
    fn add(self, other: Self) -> Self {
        RawBool(((self.0 | other.0) != 0) as u8)
    }
}

/// Adds two arrays, broadcasting their shapes.
///
/// ```
/// # use rumpy::{Array, add};
/// let column = Array::from_vec(vec![10, 20], &[2, 1])?;
/// let row = Array::from_vec(vec![1, 2, 3], &[3])?;
/// let sum = add(&column.view(), &row.view())?;
/// assert_eq!(sum.as_slice(), &[11, 12, 13, 21, 22, 23]);
/// # Ok::<(), rumpy::Error>(())
/// ```
pub fn add<T: Element>(a: &View<T>, b: &View<T>) -> Result<Array<T>> {
    let (shape, ndim) = broadcast_shape(a.shape(), b.shape())?;
    let mut out = Array::zeros(&shape[..ndim])?;
    add_into(a, b, &mut out.view_mut())?;
    Ok(out)
}

/// Like [`add`], but writes into `out`. The inputs broadcast to the shape of `out`.
pub fn add_into<T: Element>(a: &View<T>, b: &View<T>, out: &mut ViewMut<T>) -> Result<()> {
    binary(a, b, out, T::add)
}

/// Panics if the shapes do not broadcast; use [`add`] to get an error instead.
impl<T: Element> Add for &Array<T> {
    type Output = Array<T>;
    fn add(self, other: Self) -> Array<T> {
        add(&self.view(), &other.view())
            .unwrap_or_else(|e| panic!("{e}: {:?} + {:?}", self.shape(), other.shape()))
    }
}

pub fn broadcast_shape(a: &[usize], b: &[usize]) -> Result<([usize; MAX_NDIM], usize)> {
    let ndim = a.len().max(b.len());
    let mut shape = [1; MAX_NDIM];
    for s in [a, b] {
        let lead = ndim - s.len();
        for (i, &n) in s.iter().enumerate() {
            let d = &mut shape[lead + i];
            if *d == 1 {
                *d = n;
            } else if n != 1 && n != *d {
                return Err(Error::ShapeMismatch);
            }
        }
    }
    Ok((shape, ndim))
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

fn binary<T: Copy>(
    a: &View<T>,
    b: &View<T>,
    out: &mut ViewMut<T>,
    f: impl Fn(T, T) -> T + Copy,
) -> Result<()> {
    let shape = out.layout.shape();
    let ndim = shape.len();
    let sa = a.layout.broadcast(shape)?;
    let sb = b.layout.broadcast(shape)?;
    let so = out.layout.broadcast(shape)?;
    if shape.contains(&0) {
        return Ok(());
    }

    // Reorder the axes, drop those of length 1 and merge neighbours that are contiguous in memory.
    let mut dims = [1usize; MAX_NDIM];
    let mut steps = [[0isize; 3]; MAX_NDIM];
    let mut n = 0;
    for &axis in &axis_order(ndim, &[&so, &sa, &sb])[..ndim] {
        let (len, step) = (shape[axis], [so[axis], sa[axis], sb[axis]]);
        if len == 1 {
            continue;
        }
        if n > 0 && (0..3).all(|k| steps[n - 1][k] == step[k] * len as isize) {
            dims[n - 1] *= len;
            steps[n - 1] = step;
        } else {
            dims[n] = len;
            steps[n] = step;
            n += 1;
        }
    }

    let outer = n.saturating_sub(1);
    let (len, step) = (dims[outer], steps[outer]);
    let mut index = [0usize; MAX_NDIM];
    let mut at = [0isize; 3];
    loop {
        // SAFETY: `at` is the offset of an in-bounds index, and `len` and `step` walk one axis of
        // the same shape. The constructors of the views promise that all of it is valid.
        unsafe {
            inner(
                len,
                out.ptr.offset(at[0]),
                a.ptr.offset(at[1]),
                b.ptr.offset(at[2]),
                step,
                f,
            );
        }
        let mut axis = outer;
        loop {
            if axis == 0 {
                return Ok(());
            }
            axis -= 1;
            index[axis] += 1;
            for k in 0..3 {
                at[k] += steps[axis][k];
            }
            if index[axis] < dims[axis] {
                break;
            }
            for k in 0..3 {
                at[k] -= steps[axis][k] * dims[axis] as isize;
            }
            index[axis] = 0;
        }
    }
}

/// One run along the innermost axis. The common step patterns get a loop the compiler can vectorize.
#[inline]
unsafe fn inner<T: Copy>(
    len: usize,
    out: *mut T,
    a: *const T,
    b: *const T,
    step: [isize; 3],
    f: impl Fn(T, T) -> T,
) {
    unsafe {
        match step {
            [1, 1, 1] => {
                for i in 0..len {
                    out.add(i).write(f(*a.add(i), *b.add(i)));
                }
            }
            [1, 0, 1] => {
                let x = *a;
                for i in 0..len {
                    out.add(i).write(f(x, *b.add(i)));
                }
            }
            [1, 1, 0] => {
                let y = *b;
                for i in 0..len {
                    out.add(i).write(f(*a.add(i), y));
                }
            }
            [so, sa, sb] => {
                for i in 0..len as isize {
                    out.offset(i * so)
                        .write(f(*a.offset(i * sa), *b.offset(i * sb)));
                }
            }
        }
    }
}
