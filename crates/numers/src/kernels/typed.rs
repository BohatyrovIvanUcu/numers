use std::fmt;
use std::marker::PhantomData;

use crate::error::{Error, Result};
use crate::kernels::element::{Cast, Element};
use crate::kernels::walk;
use crate::layout::{MAX_NDIM, checked_count as count};

/// Shape plus strides (in elements, not bytes).
#[derive(Clone, Copy)]
pub(crate) struct Layout {
    ndim: usize,
    shape: [usize; MAX_NDIM],
    strides: [isize; MAX_NDIM],
}

impl Layout {
    fn new(shape: &[usize], strides: &[isize]) -> Result<Self> {
        if shape.len() > MAX_NDIM {
            return Err(Error::TooManyDims(shape.len()));
        }
        assert_eq!(shape.len(), strides.len());
        let mut l = Layout {
            ndim: shape.len(),
            shape: [1; MAX_NDIM],
            strides: [0; MAX_NDIM],
        };
        l.shape[..l.ndim].copy_from_slice(shape);
        l.strides[..l.ndim].copy_from_slice(strides);
        Ok(l)
    }

    fn c_order(shape: &[usize]) -> Result<Self> {
        if shape.len() > MAX_NDIM {
            return Err(Error::TooManyDims(shape.len()));
        }
        let mut strides = [0; MAX_NDIM];
        let mut step = 1;
        for i in (0..shape.len()).rev() {
            strides[i] = step;
            step *= shape[i] as isize;
        }
        Self::new(shape, &strides[..shape.len()])
    }

    pub(crate) fn shape(&self) -> &[usize] {
        &self.shape[..self.ndim]
    }

    pub(crate) fn strides(&self) -> &[isize] {
        &self.strides[..self.ndim]
    }

    fn offset(&self, index: &[usize]) -> Option<isize> {
        if index.len() != self.ndim || index.iter().zip(self.shape()).any(|(i, n)| i >= n) {
            return None;
        }
        Some(
            index
                .iter()
                .zip(&self.strides)
                .map(|(&i, &s)| i as isize * s)
                .sum(),
        )
    }

    fn t(mut self) -> Self {
        self.shape[..self.ndim].reverse();
        self.strides[..self.ndim].reverse();
        self
    }
}

/// Borrowed, read-only, possibly strided array.
#[derive(Clone, Copy)]
pub(crate) struct View<'a, T> {
    pub(crate) ptr: *const T,
    pub(crate) layout: Layout,
    life: PhantomData<&'a [T]>,
}

impl<'a, T> View<'a, T> {
    /// Builds a view from a pointer to the first element. Strides count elements, not bytes.
    ///
    /// # Safety
    /// Every element reachable through `shape` and `strides` must be aligned, initialized and
    /// valid for reads for `'a`, and nothing may write to it during that time.
    pub unsafe fn from_raw_parts(
        ptr: *const T,
        shape: &[usize],
        strides: &[isize],
    ) -> Result<Self> {
        Ok(View {
            ptr,
            layout: Layout::new(shape, strides)?,
            life: PhantomData,
        })
    }

    pub fn shape(&self) -> &[usize] {
        self.layout.shape()
    }

    /// The element at `index`, or `None` if it is out of bounds.
    pub fn get(&self, index: &[usize]) -> Option<&'a T> {
        let offset = self.layout.offset(index)?;
        // SAFETY: the index is in bounds, and `from_raw_parts` promises such elements are valid.
        Some(unsafe { &*self.ptr.offset(offset) })
    }

    /// The transposed view. Nothing is copied.
    pub fn t(self) -> Self {
        View {
            layout: self.layout.t(),
            ..self
        }
    }
}

/// Owned array, stored contiguously in row-major (C) order.
#[derive(Clone, PartialEq)]
pub(crate) struct Array<T> {
    data: Vec<T>,
    ndim: usize,
    dims: [usize; MAX_NDIM],
}

impl<T> Array<T> {
    /// Wraps `data` without copying it.
    ///
    /// ```
    /// # use numers::{Array, Error};
    /// assert!(Array::from_vec(vec![1, 2, 3, 4], &[2, 2]).is_ok());
    /// assert_eq!(
    ///     Array::from_vec(vec![1, 2, 3], &[2, 2]).unwrap_err(),
    ///     Error::LengthMismatch { data: 3, shape: 4 },
    /// );
    /// ```
    pub fn from_vec(data: Vec<T>, shape: &[usize]) -> Result<Self> {
        if shape.len() > MAX_NDIM {
            return Err(Error::TooManyDims(shape.len()));
        }
        let need = count(shape).unwrap_or(usize::MAX);
        if need != data.len() {
            return Err(Error::LengthMismatch {
                data: data.len(),
                shape: need,
            });
        }
        let mut dims = [1; MAX_NDIM];
        dims[..shape.len()].copy_from_slice(shape);
        Ok(Array {
            data,
            ndim: shape.len(),
            dims,
        })
    }

    pub fn shape(&self) -> &[usize] {
        &self.dims[..self.ndim]
    }

    /// All elements in row-major order.
    pub fn as_slice(&self) -> &[T] {
        &self.data
    }

    /// All elements in row-major order.
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        &mut self.data
    }

    pub fn into_vec(self) -> Vec<T> {
        self.data
    }

    pub fn view(&self) -> View<'_, T> {
        let layout = Layout::c_order(self.shape()).expect("checked on construction");
        View {
            ptr: self.data.as_ptr(),
            layout,
            life: PhantomData,
        }
    }
}

/// Something that can be read as a [`View`]: an [`Array`] or a `View` itself.
pub(crate) trait AsView<T> {
    fn as_view(&self) -> View<'_, T>;
}

impl<T> AsView<T> for Array<T> {
    fn as_view(&self) -> View<'_, T> {
        self.view()
    }
}

impl<T> AsView<T> for View<'_, T> {
    fn as_view(&self) -> View<'_, T> {
        View { ..*self }
    }
}

impl<T, A: AsView<T>> AsView<T> for &A {
    fn as_view(&self) -> View<'_, T> {
        (**self).as_view()
    }
}

impl<T: Copy> View<'_, T> {
    /// A new array with `f` applied to every element.
    pub fn map<U>(&self, f: impl Fn(T) -> U + Sync) -> Array<U> {
        let strides = self.layout.strides();
        // SAFETY: `a` comes from a valid view, `out` is fresh memory of the same shape.
        unsafe {
            Array::build(self.shape(), |out, s| {
                walk::unary(self.shape(), (self.ptr, strides), (out, s), f)
            })
        }
    }

    /// Converts every element like `as` does.
    ///
    /// ```
    /// # use numers::Array;
    /// let a = Array::from_vec(vec![1.9, -1.9, 300.0], &[3])?;
    /// assert_eq!(a.cast::<u8>().as_slice(), &[1, 0, 255]);
    /// # Ok::<(), numers::Error>(())
    /// ```
    pub fn cast<U: Element>(&self) -> Array<U>
    where
        T: Cast<U>,
    {
        self.map(T::cast)
    }
}

impl<T: Copy> Array<T> {
    /// A new array with `f` applied to every element.
    ///
    /// ```
    /// # use numers::Array;
    /// let a = Array::from_vec(vec![1, 2, 3], &[3])?;
    /// assert_eq!(a.map(|x| x * x + 1).as_slice(), &[2, 5, 10]);
    /// # Ok::<(), numers::Error>(())
    /// ```
    pub fn map<U>(&self, f: impl Fn(T) -> U + Sync) -> Array<U> {
        self.view().map(f)
    }

    /// Converts every element like `as` does.
    pub fn cast<U: Element>(&self) -> Array<U>
    where
        T: Cast<U>,
    {
        self.view().cast()
    }
}

impl<T> Array<T> {
    /// Allocates an array and lets `fill(pointer, strides)` write it.
    ///
    /// # Safety
    /// `shape` must be the shape of an existing array or view with at most [`MAX_NDIM`] dimensions,
    /// or what such shapes broadcast to. `fill` must write every element.
    pub(crate) unsafe fn build(shape: &[usize], fill: impl FnOnce(*mut T, &[isize])) -> Self {
        let n = count(shape).expect("the result fits in memory");
        let mut data = Vec::with_capacity(n);
        let layout = Layout::c_order(shape).expect("checked by the caller");
        fill(data.as_mut_ptr(), layout.strides());
        // SAFETY: `fill` has written all `n` elements.
        unsafe { data.set_len(n) };
        Self::from_vec(data, shape).expect("the length matches")
    }

    /// Allocates two arrays of the same shape and lets `fill` write both.
    ///
    /// # Safety
    /// As for [`Array::build`], for both outputs.
    pub(crate) unsafe fn build2<U>(
        shape: &[usize],
        fill: impl FnOnce(*mut T, &[isize], *mut U, &[isize]),
    ) -> (Self, Array<U>) {
        let n = count(shape).expect("the result fits in memory");
        let (mut d1, mut d2) = (Vec::with_capacity(n), Vec::with_capacity(n));
        let layout = Layout::c_order(shape).expect("checked by the caller");
        let s = layout.strides();
        fill(d1.as_mut_ptr(), s, d2.as_mut_ptr(), s);
        // SAFETY: `fill` has written all `n` elements in both vectors.
        unsafe {
            d1.set_len(n);
            d2.set_len(n);
        }
        (
            Self::from_vec(d1, shape).expect("the length matches"),
            Array::from_vec(d2, shape).expect("the length matches"),
        )
    }
}

impl<T: Copy + Default> Array<T> {
    /// An array of zeros (`false` for `bool`).
    pub fn zeros(shape: &[usize]) -> Result<Self> {
        let n = count(shape).ok_or(Error::LengthMismatch {
            data: 0,
            shape: usize::MAX,
        })?;
        Self::from_vec(vec![T::default(); n], shape)
    }
}

impl<T: fmt::Debug> fmt::Debug for Array<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Array")
            .field("shape", &self.shape())
            .field("data", &self.data)
            .finish()
    }
}
