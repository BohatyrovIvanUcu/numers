//! The single core array type [`Array`] on a shared [`Storage`] with hybrid 64D [`Layout`].

use std::sync::Arc;

use crate::dtype::{DType, Item};
use crate::error::{Error, Result};
use crate::layout::{CopyOrder, Layout, Order, Strides, checked_count, contiguous_strides};
use crate::scalar::Scalar;
use crate::storage::Storage;

/// An n-dimensional strided array of [`DType`] elements on a shared [`Storage`].
#[derive(Clone, Debug)]
pub struct Array {
    storage: Arc<Storage>,
    /// Bytes from the start of [`Self::storage`] to element `[0, 0, ...]`.
    offset: usize,
    dtype: DType,
    layout: Layout,
    writeable: bool,
}

impl Array {
    /// Constructs an array on `storage` after validating rank (`<= MAX_NDIM`), alignment, and that
    /// every reachable element falls within `storage`.
    pub fn new(
        storage: Arc<Storage>,
        offset: usize,
        dtype: DType,
        shape: &[usize],
        strides: &[isize],
        writeable: bool,
    ) -> Result<Self> {
        let layout = Layout::new(shape, strides)?;
        check_bounds(&storage, offset, dtype, &layout)?;
        Ok(Array {
            storage,
            offset,
            dtype,
            layout,
            writeable,
        })
    }

    /// Zero-initialized array of `dtype` and `shape` laid out in `order`.
    pub fn zeros(dtype: DType, shape: &[usize], order: Order) -> Result<Self> {
        let layout = Layout::contiguous(shape, dtype.size(), order)?;
        let count = checked_count(shape).ok_or(Error::InvalidValue)?;
        let bytes = count
            .checked_mul(dtype.size())
            .filter(|&b| b <= isize::MAX as usize)
            .ok_or(Error::InvalidValue)?;
        let storage = Arc::new(Storage::zeroed(bytes));
        Ok(Array {
            storage,
            offset: 0,
            dtype,
            layout,
            writeable: true,
        })
    }

    /// Uninitialized-semantics allocation (backed by zeroed OS pages for memory safety).
    pub fn empty(dtype: DType, shape: &[usize], order: Order) -> Result<Self> {
        Self::zeros(dtype, shape, order)
    }

    /// One-initialized array of `dtype` and `shape` laid out in `order`.
    pub fn ones(dtype: DType, shape: &[usize], order: Order) -> Result<Self> {
        Self::full(dtype, shape, Scalar::one(dtype)?, order)
    }

    /// Array of `dtype` and `shape` filled with `value`.
    pub fn full(dtype: DType, shape: &[usize], value: Scalar, order: Order) -> Result<Self> {
        let val = value.cast_checked(dtype)?;
        let out = Self::zeros(dtype, shape, order)?;
        if out.is_empty() {
            return Ok(out);
        }
        let n = out.len();
        let es = dtype.size();
        let mut ptr = out.as_ptr();
        // SAFETY: `out` is contiguous, uniquely owned, and holds `n` aligned elements of `dtype`.
        unsafe {
            for _ in 0..n {
                val.write_to(ptr);
                ptr = ptr.add(es);
            }
        }
        Ok(out)
    }

    /// Row-major array taking ownership of `data` without copying it.
    pub fn from_vec<T: Item>(data: Vec<T>, shape: &[usize]) -> Result<Self> {
        let need = checked_count(shape).unwrap_or(usize::MAX);
        if need != data.len() {
            return Err(Error::LengthMismatch {
                data: data.len(),
                shape: need,
            });
        }
        let storage = Arc::new(Storage::from_vec(data));
        let strides = contiguous_strides(shape, T::DTYPE.size(), Order::C)?;
        Self::new(storage, 0, T::DTYPE, shape, &strides, true)
    }

    /// A 0-d array holding `scalar`.
    pub fn from_scalar(scalar: Scalar) -> Result<Self> {
        let dt = scalar.dtype();
        let out = Self::zeros(dt, &[], Order::C)?;
        // SAFETY: `out` holds one aligned element of `dt`.
        unsafe { scalar.write_to(out.as_ptr()) };
        Ok(out)
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    pub fn ndim(&self) -> usize {
        self.layout.ndim()
    }

    pub fn layout(&self) -> &Layout {
        &self.layout
    }

    pub fn shape(&self) -> &[usize] {
        self.layout.shape()
    }

    /// Byte strides per axis, matching NumPy.
    pub fn strides(&self) -> &[isize] {
        self.layout.strides()
    }

    /// Element strides per axis. Exact because [`Array::new`] checks stride alignment.
    pub fn element_strides(&self) -> Strides {
        self.layout.element_strides(self.dtype.size())
    }

    #[allow(dead_code)]
    pub(crate) fn element_strides_buf(&self) -> [isize; crate::layout::MAX_NDIM] {
        self.element_strides().to_buf(0)
    }

    pub fn len(&self) -> usize {
        self.layout.len()
    }

    pub fn is_empty(&self) -> bool {
        self.layout.is_empty()
    }

    pub fn itemsize(&self) -> usize {
        self.dtype.size()
    }

    pub fn nbytes(&self) -> usize {
        self.len() * self.dtype.size()
    }

    pub fn storage(&self) -> &Arc<Storage> {
        &self.storage
    }

    /// Byte offset from the start of [`Self::storage`] to element `[0, 0, ...]`.
    pub fn offset(&self) -> usize {
        self.offset
    }

    pub fn is_writeable(&self) -> bool {
        self.writeable
    }

    /// Marks this handle read-only. Cannot be reversed.
    pub fn set_read_only(&mut self) {
        self.writeable = false;
    }

    /// Pointer to element `[0, 0, ...]`.
    pub fn as_ptr(&self) -> *mut u8 {
        // SAFETY: validated in `Array::new`.
        unsafe { self.storage.as_ptr().add(self.offset) }
    }

    pub fn is_c_contiguous(&self) -> bool {
        self.layout.is_c_contiguous(self.dtype.size())
    }

    pub fn is_f_contiguous(&self) -> bool {
        self.layout.is_f_contiguous(self.dtype.size())
    }

    pub fn is_aligned(&self) -> bool {
        let align = self.dtype.align().max(1);
        (self.as_ptr() as usize).is_multiple_of(align)
            && self
                .shape()
                .iter()
                .zip(self.strides())
                .all(|(&n, &s)| n <= 1 || s % align as isize == 0)
    }

    pub fn shares_storage(&self, other: &Array) -> bool {
        Arc::ptr_eq(&self.storage, &other.storage)
    }

    /// Strided zero-copy view `delta` bytes from `self`'s base element.
    pub fn view(&self, delta: isize, shape: &[usize], strides: &[isize]) -> Result<Self> {
        let offset = (self.offset as isize)
            .checked_add(delta)
            .ok_or(Error::InvalidValue)?;
        let offset = usize::try_from(offset).map_err(|_| Error::InvalidValue)?;
        Self::new(
            self.storage.clone(),
            offset,
            self.dtype,
            shape,
            strides,
            self.writeable,
        )
    }

    /// Reinterpret this view's bytes as `dtype` with modified shape/strides.
    pub fn view_with_dtype(
        &self,
        dtype: DType,
        delta: isize,
        shape: &[usize],
        strides: &[isize],
    ) -> Result<Self> {
        let offset = (self.offset as isize)
            .checked_add(delta)
            .ok_or(Error::InvalidValue)?;
        let offset = usize::try_from(offset).map_err(|_| Error::InvalidValue)?;
        Self::new(
            self.storage.clone(),
            offset,
            dtype,
            shape,
            strides,
            self.writeable,
        )
    }

    /// Permute axes in place without copying.
    pub fn permute(&self, perm: &[usize]) -> Result<Self> {
        let n = self.ndim();
        let mut seen = [false; crate::layout::MAX_NDIM];
        if perm.len() != n
            || perm
                .iter()
                .any(|&p| p >= n || std::mem::replace(&mut seen[p], true))
        {
            return Err(Error::NotAPermutation);
        }
        let shape: Vec<_> = perm.iter().map(|&p| self.shape()[p]).collect();
        let strides: Vec<_> = perm.iter().map(|&p| self.strides()[p]).collect();
        self.view(0, &shape, &strides)
    }

    /// Full axis reversal transpose without copying.
    pub fn t(&self) -> Self {
        let perm: Vec<_> = (0..self.ndim()).rev().collect();
        self.permute(&perm).expect("a reversal is a permutation")
    }

    /// Matrix transpose (swapping the last two axes) without copying.
    pub fn m_t(&self) -> Result<Self> {
        let n = self.ndim();
        if n < 2 {
            return Err(Error::InvalidValue);
        }
        let mut perm: Vec<_> = (0..n).collect();
        perm.swap(n - 2, n - 1);
        self.permute(&perm)
    }

    /// Slice along `axis`: elements `start, start + step, ...`, `len` of them.
    pub fn slice(&self, axis: usize, start: usize, step: isize, len: usize) -> Result<Self> {
        if axis >= self.ndim() {
            return Err(Error::AxisOutOfRange {
                axis,
                ndim: self.ndim(),
            });
        }
        let n = self.shape()[axis];
        let last = len
            .checked_sub(1)
            .map(|k| start as isize + k as isize * step);
        if len > 0 && (start >= n || last.is_none_or(|l| l < 0 || l >= n as isize)) {
            return Err(Error::IndexOutOfRange {
                index: last.unwrap_or(start as isize),
                len: n,
            });
        }
        let mut shape = self.shape().to_vec();
        let mut strides = self.strides().to_vec();
        shape[axis] = len;
        strides[axis] *= step;
        let delta = if len > 0 {
            start as isize * self.strides()[axis]
        } else {
            0
        };
        self.view(delta, &shape, &strides)
    }

    /// Zero-copy reshape when C-contiguous; `None` if a copy would be needed.
    pub fn reshape(&self, shape: &[usize]) -> Option<Self> {
        if checked_count(shape)? != self.len() || !self.is_c_contiguous() {
            return None;
        }
        let strides = contiguous_strides(shape, self.dtype.size(), Order::C).ok()?;
        self.view(0, shape, &strides).ok()
    }

    /// Broadcast view onto `shape` without copying.
    pub fn broadcast_to(&self, shape: &[usize]) -> Result<Self> {
        let strides = crate::layout::broadcast_strides(self.shape(), self.strides(), shape)?;
        self.view(0, shape, &strides)
    }

    /// Reads the scalar at `index`.
    pub fn get_scalar(&self, index: &[usize]) -> Result<Scalar> {
        let off = self.layout.offset_of(index)?;
        // SAFETY: `offset_of` validated rank and bounds inside `self`'s checked `Storage`.
        unsafe { Scalar::read_from(self.dtype, self.as_ptr().offset(off)) }
    }

    /// Writes `value` (checked cast) at `index`.
    pub fn set_scalar(&self, index: &[usize], value: Scalar) -> Result<()> {
        if !self.writeable {
            return Err(Error::ReadOnly);
        }
        let off = self.layout.offset_of(index)?;
        let val = value.cast_checked(self.dtype)?;
        // SAFETY: `self.writeable` and `offset_of` bounds validated.
        unsafe { val.write_to(self.as_ptr().offset(off)) };
        Ok(())
    }

    /// Reads element at flat C-order index `flat`.
    pub fn item_flat(&self, flat: usize) -> Result<Scalar> {
        let total = self.len();
        if flat >= total {
            return Err(Error::IndexOutOfRange {
                index: flat as isize,
                len: total,
            });
        }
        let mut rem = flat;
        let mut off = 0isize;
        for (&dim, &st) in self.shape().iter().zip(self.strides()).rev() {
            let coord = rem % dim;
            rem /= dim;
            off += coord as isize * st;
        }
        // SAFETY: `off` sums valid coordinate strides within `self`.
        unsafe { Scalar::read_from(self.dtype, self.as_ptr().offset(off)) }
    }

    /// Typed read-only pointer and element strides (`None` on dtype mismatch).
    pub fn as_raw<T: Item>(&self) -> Option<(*const T, Strides)> {
        (self.dtype == T::DTYPE)
            .then(|| (self.as_ptr().cast_const().cast(), self.element_strides()))
    }

    /// Typed writable pointer and element strides (`None` on dtype mismatch or read-only).
    pub fn as_raw_mut<T: Item>(&self) -> Option<(*mut T, Strides)> {
        let (ptr, strides) = self.as_raw::<T>()?;
        self.writeable.then_some((ptr.cast_mut(), strides))
    }

    /// Copies elements into a row-major `Vec<T>`.
    pub fn to_vec<T: Item>(&self) -> Option<Vec<T>> {
        if self.dtype != T::DTYPE {
            return None;
        }
        let copy = self.copy(Order::C);
        let n = copy.len();
        // SAFETY: `copy` holds `n` contiguous aligned `T` elements.
        Some(unsafe { std::slice::from_raw_parts(copy.as_ptr().cast::<T>(), n).to_vec() })
    }

    /// Copies elements into a fresh storage laid out in `order`.
    pub fn copy(&self, order: Order) -> Self {
        let out = Self::zeros(self.dtype, self.shape(), order).expect("same shape as self");
        let strides = self.element_strides();
        let copy_fn = match order {
            Order::C => crate::kernels::shape::copy_strided_c,
            Order::F => crate::kernels::shape::copy_strided_f,
        };
        // SAFETY: `Array::new` verified bounds/alignment of `self`; `out` is contiguous and newly allocated.
        unsafe {
            copy_fn(
                self.shape(),
                self.as_ptr(),
                &strides,
                out.as_ptr(),
                self.dtype.size(),
            )
        };
        out
    }

    /// Copies elements according to NumPy's `C`/`F`/`A`/`K` `CopyOrder`.
    pub fn copy_with(&self, order: CopyOrder) -> Self {
        match order {
            CopyOrder::C => self.copy(Order::C),
            CopyOrder::F => self.copy(Order::F),
            CopyOrder::A => {
                if self.is_f_contiguous() && !self.is_c_contiguous() {
                    self.copy(Order::F)
                } else {
                    self.copy(Order::C)
                }
            }
            CopyOrder::K => {
                let n = self.ndim();
                if n <= 1 || self.is_c_contiguous() {
                    return self.copy(Order::C);
                }
                if self.is_f_contiguous() {
                    return self.copy(Order::F);
                }
                let es = self.element_strides();
                let axes = crate::layout::axis_order(n, &[&es]).expect("same ndim");
                let src = self.permute(&axes).expect("axes is a permutation");
                let out = src.copy(Order::C);
                let mut back = vec![0; n];
                for (i, &ax) in axes.iter().enumerate() {
                    back[ax] = i;
                }
                out.permute(&back).expect("inverse permutation")
            }
        }
    }

    /// Exclusive mutable contiguous slice when uniquely owned, not exported, and C-contiguous.
    pub fn as_mut_slice<T: Item>(&mut self) -> Option<&mut [T]> {
        if self.dtype != T::DTYPE || !self.writeable || !self.is_c_contiguous() {
            return None;
        }
        let n = self.len();
        let storage = Arc::get_mut(&mut self.storage)?;
        if storage.exports() > 0 {
            return None;
        }
        // SAFETY: unique mutable storage, zero exports, C-contiguous in bounds.
        Some(unsafe { std::slice::from_raw_parts_mut(storage.as_ptr().add(self.offset).cast(), n) })
    }
}

fn check_bounds(storage: &Storage, offset: usize, dtype: DType, layout: &Layout) -> Result<()> {
    let bad = Err(Error::InvalidValue);
    let size = dtype.size();
    let align = dtype.align().max(1);
    if offset > storage.len()
        || !(storage.as_ptr() as usize)
            .wrapping_add(offset)
            .is_multiple_of(align)
    {
        return bad;
    }
    if layout.is_empty() {
        return Ok(());
    }
    let (mut low, mut high) = (offset as isize, offset as isize);
    for (&n, &s) in layout.shape().iter().zip(layout.strides()) {
        if n > 1 && s % align as isize != 0 {
            return bad;
        }
        let reach = s.checked_mul(n as isize - 1).ok_or(Error::InvalidValue)?;
        if reach < 0 {
            low = low.checked_add(reach).ok_or(Error::InvalidValue)?;
        } else {
            high = high.checked_add(reach).ok_or(Error::InvalidValue)?;
        }
    }
    let end = high.checked_add(size as isize).ok_or(Error::InvalidValue)?;
    if low < 0 || end as usize > storage.len() {
        return bad;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn arange(n: usize) -> Array {
        Array::from_vec((0..n as i64).collect::<Vec<_>>(), &[n]).unwrap()
    }

    #[test]
    fn views_share_and_outlive() {
        let a = arange(12).reshape(&[3, 4]).unwrap();
        let col = a.slice(1, 1, 2, 2).unwrap();
        drop(a);
        assert_eq!(col.shape(), &[3, 2]);
        assert_eq!(col.to_vec::<i64>().unwrap(), [1, 3, 5, 7, 9, 11]);
        assert!(!col.is_c_contiguous());
        let t = col.t();
        assert_eq!(t.to_vec::<i64>().unwrap(), [1, 5, 9, 3, 7, 11]);
    }

    #[test]
    fn reversed_slices() {
        let a = arange(5);
        let r = a.slice(0, 4, -1, 5).unwrap();
        assert_eq!(r.to_vec::<i64>().unwrap(), [4, 3, 2, 1, 0]);
        let r2 = r.slice(0, 3, -2, 2).unwrap();
        assert_eq!(r2.to_vec::<i64>().unwrap(), [1, 3]);
        assert!(r.slice(0, 1, -2, 2).is_err());
    }

    #[test]
    fn nothing_out_of_bounds() {
        let a = arange(6);
        assert!(a.slice(0, 2, 1, 5).is_err());
        assert!(a.slice(0, 0, -1, 2).is_err());
        assert!(a.view(8, &[6], &[8]).is_err());
        assert!(a.view(0, &[2, 3], &[24, 8]).is_ok());
        assert!(a.view(0, &[2, 4], &[24, 8]).is_err());
        assert!(a.view(-8, &[1], &[8]).is_err());
        assert!(a.view(4, &[1], &[8]).is_err());
        assert!(a.view(0, &[3], &[isize::MAX]).is_err());
        assert!(a.view(48, &[0], &[8]).is_ok());
        assert!(a.view(0, &[usize::MAX], &[0]).is_ok());
    }

    #[test]
    fn zeros_ones_full_and_orders() {
        let f = Array::zeros(DType::F32, &[2, 3], Order::F).unwrap();
        assert_eq!(f.strides(), &[4, 8]);
        assert!(f.is_f_contiguous() && !f.is_c_contiguous());
        assert_eq!(f.to_vec::<f32>().unwrap(), [0.0; 6]);
        let o = Array::ones(DType::I32, &[2, 2], Order::C).unwrap();
        assert_eq!(o.to_vec::<i32>().unwrap(), [1, 1, 1, 1]);
        let fl = Array::full(DType::F64, &[2], Scalar::F64(3.5), Order::C).unwrap();
        assert_eq!(fl.to_vec::<f64>().unwrap(), [3.5, 3.5]);
        let s = Array::from_scalar(Scalar::U16(42)).unwrap();
        assert_eq!(s.ndim(), 0);
        assert_eq!(s.get_scalar(&[]).unwrap(), Scalar::U16(42));
    }

    #[test]
    fn writes_and_scalar_indexing() {
        let mut a = Array::from_vec(vec![1.0f64, 2.0, 3.0], &[3]).unwrap();
        a.as_mut_slice::<f64>().unwrap()[1] = 20.0;
        let view = a.clone();
        assert!(a.as_mut_slice::<f64>().is_none());
        drop(view);
        a.set_scalar(&[2], Scalar::I64(30)).unwrap();
        assert_eq!(a.item_flat(2).unwrap(), Scalar::F64(30.0));
        a.set_read_only();
        assert_eq!(
            a.set_scalar(&[0], Scalar::F64(1.0)).unwrap_err(),
            Error::ReadOnly
        );
    }

    #[test]
    fn high_dimensional_arrays_10d_and_64d() {
        let shape10 = [2, 1, 2, 1, 2, 1, 2, 1, 1, 3];
        let a10 = Array::ones(DType::F32, &shape10, Order::C).unwrap();
        assert_eq!(a10.ndim(), 10);
        assert_eq!(a10.len(), 48);
        assert_eq!(a10.m_t().unwrap().shape(), &[2, 1, 2, 1, 2, 1, 2, 1, 3, 1]);
        let copied = a10.copy(Order::F);
        assert!(copied.is_f_contiguous());

        let shape64 = [1usize; crate::MAX_NDIM];
        let a64 = Array::full(DType::I8, &shape64, Scalar::I8(7), Order::C).unwrap();
        assert_eq!(a64.ndim(), 64);
        assert_eq!(a64.item_flat(0).unwrap(), Scalar::I8(7));

        let too_many = [1usize; crate::MAX_NDIM + 1];
        assert_eq!(
            Array::zeros(DType::U8, &too_many, Order::C).unwrap_err(),
            Error::TooManyDims(65)
        );
    }

    #[test]
    fn opaque_bytes() {
        let d = DType::opaque(24, 8).unwrap();
        assert!(DType::opaque(3, 2).is_err() && DType::opaque(8, 3).is_err());
        let a = Array::zeros(d, &[4], Order::C).unwrap();
        assert_eq!(a.strides(), &[24]);
        assert_eq!(a.copy(Order::C).len(), 4);
    }
}
