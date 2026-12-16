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

    fn byte_bounds(&self) -> (usize, usize) {
        if self.is_empty() {
            return (self.offset, self.offset);
        }
        let (mut low, mut high) = (self.offset as isize, self.offset as isize);
        for (&n, &s) in self.shape().iter().zip(self.strides()) {
            let reach = s * (n as isize - 1);
            if reach < 0 {
                low += reach;
            } else {
                high += reach;
            }
        }
        let end = high + self.dtype.size() as isize;
        (low as usize, end as usize)
    }

    /// Conservative check for whether writing `self` could affect reads from `other`.
    pub fn may_overlap(&self, other: &Array) -> bool {
        if !self.shares_storage(other) || self.is_empty() || other.is_empty() {
            return false;
        }
        let (a_low, a_high) = self.byte_bounds();
        let (b_low, b_high) = other.byte_bounds();
        a_low < b_high && b_low < a_high
    }

    /// True when `self` and `other` reference the exact same elements in the exact same order.
    pub fn same_layout(&self, other: &Array) -> bool {
        self.shares_storage(other)
            && self.offset == other.offset
            && self.dtype == other.dtype
            && self.shape() == other.shape()
            && self.strides() == other.strides()
    }

    /// True if any axis of length > 1 has a zero stride (so multiple indices alias one slot).
    pub fn has_internal_overlap(&self) -> bool {
        self.shape()
            .iter()
            .zip(self.strides())
            .any(|(&n, &s)| n > 1 && s == 0)
    }

    /// Allocates a new array of `dtype` and `shape`, laid out in NumPy's `"K"` memory order
    /// derived from `inputs`, falling back to C order when there are no compatible inputs.
    pub fn alloc_k_order(dtype: DType, shape: &[usize], inputs: &[&Array]) -> Result<Self> {
        let ndim = shape.len();
        if ndim <= 1 || shape.contains(&0) {
            return Self::zeros(dtype, shape, Order::C);
        }
        let mut strides = Vec::with_capacity(inputs.len());
        for inp in inputs {
            if let Ok(mut bs) = crate::layout::broadcast_strides(inp.shape(), inp.strides(), shape)
            {
                for (ax, &d) in shape.iter().enumerate() {
                    if d == 1 {
                        bs[ax] = 0;
                    }
                }
                strides.push(bs);
            }
        }
        if strides.is_empty() {
            return Self::zeros(dtype, shape, Order::C);
        }
        let stride_refs: Vec<&[isize]> = strides.iter().map(|s| s.as_slice()).collect();
        let order = crate::layout::axis_order(ndim, &stride_refs)?;
        let mut laid = crate::layout::Dims::filled(ndim, 0)?;
        let mut back = crate::layout::Dims::filled(ndim, 0)?;
        for (i, &ax) in order.iter().enumerate() {
            laid[i] = shape[ax];
            back[ax] = i;
        }
        Self::zeros(dtype, &laid, Order::C)?.permute(&back)
    }

    /// Contiguous read-only slice when `T` matches `dtype` and the array is C-contiguous.
    ///
    /// Callers must not mutate aliasing views while holding the returned slice.
    pub fn as_slice<T: Item>(&self) -> Option<&[T]> {
        if self.dtype != T::DTYPE || !self.is_c_contiguous() {
            return None;
        }
        let n = self.len();
        if n == 0 {
            return Some(&[]);
        }
        // SAFETY: `self.dtype == T::DTYPE`, layout is C-contiguous, and bounds/alignment were checked.
        Some(unsafe { std::slice::from_raw_parts(self.as_ptr().cast::<T>(), n) })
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

    fn check_dtype(&self, expected: DType) -> Result<()> {
        if self.dtype != expected {
            return Err(Error::IncompatibleDType {
                expected,
                got: self.dtype,
            });
        }
        Ok(())
    }

    fn check_write_target(&self, expected: DType) -> Result<()> {
        if !self.writeable {
            return Err(Error::ReadOnly);
        }
        if self.has_internal_overlap() {
            return Err(Error::InvalidValue);
        }
        self.check_dtype(expected)
    }

    fn move_axis_to_back(&self, ax: usize) -> Result<std::borrow::Cow<'_, Array>> {
        let ndim = self.ndim();
        if ax + 1 == ndim {
            return Ok(std::borrow::Cow::Borrowed(self));
        }
        let mut perm = crate::layout::Dims::filled(ndim, 0)?;
        let mut k = 0;
        for i in 0..ndim {
            if i != ax {
                perm[k] = i;
                k += 1;
            }
        }
        perm[k] = ax;
        Ok(std::borrow::Cow::Owned(self.permute(&perm)?))
    }

    /// Calls `f` sequentially on every element of `self`.
    pub fn for_each_strided<T: Item>(&self, mut f: impl FnMut(T)) -> Result<()> {
        self.check_dtype(T::DTYPE)?;
        if self.is_empty() {
            return Ok(());
        }
        let es = self.element_strides();
        let base = self.as_ptr().cast::<T>().cast_const();
        crate::kernels::walk::walk(self.shape(), [es.as_slice()], |at, len, step| {
            // SAFETY: `walk` yields valid aligned element offsets within `self`.
            unsafe {
                let ptr = base.offset(at[0]);
                if step[0] == 1 {
                    for i in 0..len {
                        f(*ptr.add(i));
                    }
                } else {
                    for i in 0..len as isize {
                        f(*ptr.offset(i * step[0]));
                    }
                }
            }
        });
        Ok(())
    }

    /// Calls `f` sequentially on a mutable copy of each element and writes back the updated value.
    pub fn for_each_strided_mut<T: Item>(&self, mut f: impl FnMut(&mut T)) -> Result<()> {
        if !self.writeable {
            return Err(Error::ReadOnly);
        }
        self.check_dtype(T::DTYPE)?;
        if self.is_empty() {
            return Ok(());
        }
        let es = self.element_strides();
        let base = self.as_ptr().cast::<T>();
        crate::kernels::walk::walk(self.shape(), [es.as_slice()], |at, len, step| {
            // SAFETY: `self.writeable` and `T::DTYPE` verified; reads/writes stay within `self`.
            unsafe {
                let ptr = base.offset(at[0]);
                for i in 0..len as isize {
                    let elem = ptr.offset(i * step[0]);
                    let mut val = elem.read();
                    f(&mut val);
                    elem.write(val);
                }
            }
        });
        Ok(())
    }

    /// Walks elements in row-major order, yielding each element's coordinates and [`Scalar`] value.
    pub fn for_each_scalar(&self, mut f: impl FnMut(&[usize], Scalar)) -> Result<()> {
        if matches!(self.dtype, DType::Opaque { .. }) {
            return Err(Error::InvalidValue);
        }
        if self.is_empty() {
            return Ok(());
        }
        let base = self.as_ptr().cast_const();
        if self.ndim() == 0 {
            // SAFETY: non-opaque 0-d array has 1 valid aligned element at `base`.
            let val = unsafe { Scalar::read_from(self.dtype, base)? };
            f(&[], val);
            return Ok(());
        }
        let shape = self.shape();
        let strides = self.strides();
        let ndim = shape.len();
        let outer = ndim - 1;
        let last_len = shape[outer];
        let last_stride = strides[outer];
        let mut coord = crate::layout::Dims::filled(ndim, 0)?;
        crate::kernels::walk::lines(shape, [strides], |outer_idx, at| {
            coord[..outer].copy_from_slice(outer_idx);
            for i in 0..last_len {
                coord[outer] = i;
                let off = at[0] + i as isize * last_stride;
                // SAFETY: `lines` + inner index stay within bounds of `self` and dtype is non-opaque.
                let val = unsafe { Scalar::read_from(self.dtype, base.offset(off)) }
                    .expect("non-opaque dtype");
                f(&coord, val);
            }
        });
        Ok(())
    }

    /// Applies `f` elementwise to `self`, allocating the output in K-order.
    pub fn map_unary<I: Item, O: Item>(&self, f: impl Fn(I) -> O + Sync) -> Result<Array> {
        self.check_dtype(I::DTYPE)?;
        let out = Self::alloc_k_order(O::DTYPE, self.shape(), &[self])?;
        if !out.is_empty() {
            let sa = self.element_strides();
            let so = out.element_strides();
            // SAFETY: dtypes, shapes, and strides match; `out` is uniquely allocated.
            unsafe {
                crate::kernels::walk::unary(
                    self.shape(),
                    (self.as_ptr().cast::<I>(), &sa),
                    (out.as_ptr().cast::<O>(), &so),
                    f,
                );
            }
        }
        Ok(out)
    }

    /// Applies `f` elementwise from `self` into `out`, broadcasting and guarding against overlap.
    pub fn map_unary_into<I: Item, O: Item>(
        &self,
        out: &Array,
        f: impl Fn(I) -> O + Sync,
    ) -> Result<()> {
        out.check_write_target(O::DTYPE)?;
        self.check_dtype(I::DTYPE)?;
        let b_src = self.broadcast_to(out.shape())?;
        if out.is_empty() {
            return Ok(());
        }
        let src = detach_if_overlaps(&b_src, out, true);
        let sa = src.element_strides();
        let so = out.element_strides();
        // SAFETY: `src` is detached if it aliases `out` incompatibly; `out` has no internal overlap.
        unsafe {
            crate::kernels::walk::unary(
                out.shape(),
                (src.as_ptr().cast::<I>(), &sa),
                (out.as_ptr().cast::<O>(), &so),
                f,
            );
        }
        Ok(())
    }

    /// Applies binary `f` over broadcasted `self` and `other`, allocating the output in K-order.
    pub fn map_binary<A: Item, B: Item, O: Item>(
        &self,
        other: &Array,
        f: impl Fn(A, B) -> O + Sync,
    ) -> Result<Array> {
        self.check_dtype(A::DTYPE)?;
        other.check_dtype(B::DTYPE)?;
        let shape = crate::layout::broadcast_shapes(self.shape(), other.shape())?;
        let ba = self.broadcast_to(&shape)?;
        let bb = other.broadcast_to(&shape)?;
        let out = Self::alloc_k_order(O::DTYPE, &shape, &[&ba, &bb])?;
        if !out.is_empty() {
            let sa = ba.element_strides();
            let sb = bb.element_strides();
            let so = out.element_strides();
            // SAFETY: dtypes/shapes/strides match and `out` is freshly allocated.
            unsafe {
                crate::kernels::walk::binary(
                    &shape,
                    (ba.as_ptr().cast::<A>(), &sa),
                    (bb.as_ptr().cast::<B>(), &sb),
                    (out.as_ptr().cast::<O>(), &so),
                    f,
                );
            }
        }
        Ok(out)
    }

    /// Applies binary `f` from `self` and `other` into `out`, broadcasting and guarding overlap.
    pub fn map_binary_into<A: Item, B: Item, O: Item>(
        &self,
        other: &Array,
        out: &Array,
        f: impl Fn(A, B) -> O + Sync,
    ) -> Result<()> {
        out.check_write_target(O::DTYPE)?;
        self.check_dtype(A::DTYPE)?;
        other.check_dtype(B::DTYPE)?;
        let ba = self.broadcast_to(out.shape())?;
        let bb = other.broadcast_to(out.shape())?;
        if out.is_empty() {
            return Ok(());
        }
        let a_src = detach_if_overlaps(&ba, out, true);
        let b_src = detach_if_overlaps(&bb, out, false);
        let sa = a_src.element_strides();
        let sb = b_src.element_strides();
        let so = out.element_strides();
        // SAFETY: `a_src` aliases `out` only with matching layout/dtype; `b_src` never aliases `out`.
        unsafe {
            crate::kernels::walk::binary(
                out.shape(),
                (a_src.as_ptr().cast::<A>(), &sa),
                (b_src.as_ptr().cast::<B>(), &sb),
                (out.as_ptr().cast::<O>(), &so),
                f,
            );
        }
        Ok(())
    }

    /// Applies ternary `f` over broadcasted `self`, `b`, `c`, allocating output in K-order.
    pub fn map_ternary<A: Item, B: Item, C: Item, O: Item>(
        &self,
        b: &Array,
        c: &Array,
        f: impl Fn(A, B, C) -> O + Sync,
    ) -> Result<Array> {
        self.check_dtype(A::DTYPE)?;
        b.check_dtype(B::DTYPE)?;
        c.check_dtype(C::DTYPE)?;
        let shape = crate::layout::broadcast_many(&[self.shape(), b.shape(), c.shape()])?;
        let ba = self.broadcast_to(&shape)?;
        let bb = b.broadcast_to(&shape)?;
        let bc = c.broadcast_to(&shape)?;
        let out = Self::alloc_k_order(O::DTYPE, &shape, &[&ba, &bb, &bc])?;
        if !out.is_empty() {
            let sa = ba.element_strides();
            let sb = bb.element_strides();
            let sc = bc.element_strides();
            let so = out.element_strides();
            // SAFETY: dtypes/shapes/strides match and `out` is freshly allocated.
            unsafe {
                crate::kernels::walk::ternary(
                    &shape,
                    (ba.as_ptr().cast::<A>(), &sa),
                    (bb.as_ptr().cast::<B>(), &sb),
                    (bc.as_ptr().cast::<C>(), &sc),
                    (out.as_ptr().cast::<O>(), &so),
                    f,
                );
            }
        }
        Ok(out)
    }

    /// Applies ternary `f` from `self`, `b`, `c` into `out`, broadcasting and guarding overlap.
    pub fn map_ternary_into<A: Item, B: Item, C: Item, O: Item>(
        &self,
        b: &Array,
        c: &Array,
        out: &Array,
        f: impl Fn(A, B, C) -> O + Sync,
    ) -> Result<()> {
        out.check_write_target(O::DTYPE)?;
        self.check_dtype(A::DTYPE)?;
        b.check_dtype(B::DTYPE)?;
        c.check_dtype(C::DTYPE)?;
        let ba = self.broadcast_to(out.shape())?;
        let bb = b.broadcast_to(out.shape())?;
        let bc = c.broadcast_to(out.shape())?;
        if out.is_empty() {
            return Ok(());
        }
        let a_src = detach_if_overlaps(&ba, out, false);
        let b_src = detach_if_overlaps(&bb, out, false);
        let c_src = detach_if_overlaps(&bc, out, false);
        let sa = a_src.element_strides();
        let sb = b_src.element_strides();
        let sc = c_src.element_strides();
        let so = out.element_strides();
        // SAFETY: any input overlapping `out` was detached to a fresh buffer; `out` has no internal overlap.
        unsafe {
            crate::kernels::walk::ternary(
                out.shape(),
                (a_src.as_ptr().cast::<A>(), &sa),
                (b_src.as_ptr().cast::<B>(), &sb),
                (c_src.as_ptr().cast::<C>(), &sc),
                (out.as_ptr().cast::<O>(), &so),
                f,
            );
        }
        Ok(())
    }

    /// Visits every 1-D lane along `axis` with its outer coordinates, zero-copy when stride-1.
    pub fn for_each_row<T: Item>(
        &self,
        axis: isize,
        mut f: impl FnMut(&[usize], &[T]),
    ) -> Result<()> {
        self.check_dtype(T::DTYPE)?;
        let ax = crate::layout::resolve_axis(axis, self.ndim())?;
        if self.is_empty() {
            return Ok(());
        }
        let view = self.move_axis_to_back(ax)?;
        let shape = view.shape();
        let es = view.element_strides();
        let row_len = shape[shape.len() - 1];
        let inner_step = es[es.len() - 1];
        let base = view.as_ptr().cast::<T>().cast_const();
        let mut scratch = if inner_step == 1 {
            Vec::new()
        } else {
            Vec::with_capacity(row_len)
        };
        crate::kernels::walk::lines(shape, [&es], |idx, at| {
            // SAFETY: `lines` yields valid lane starts within `view`.
            unsafe {
                let ptr = base.offset(at[0]);
                if inner_step == 1 {
                    f(idx, std::slice::from_raw_parts(ptr, row_len));
                } else {
                    scratch.clear();
                    for i in 0..row_len as isize {
                        scratch.push(*ptr.offset(i * inner_step));
                    }
                    f(idx, &scratch);
                }
            }
        });
        Ok(())
    }

    /// Mutably visits every 1-D lane along `axis` with its outer coordinates, zero-copy when stride-1.
    pub fn for_each_row_mut<T: Item>(
        &self,
        axis: isize,
        mut f: impl FnMut(&[usize], &mut [T]),
    ) -> Result<()> {
        self.check_write_target(T::DTYPE)?;
        let ax = crate::layout::resolve_axis(axis, self.ndim())?;
        if self.is_empty() {
            return Ok(());
        }
        let view = self.move_axis_to_back(ax)?;
        let shape = view.shape();
        let es = view.element_strides();
        let row_len = shape[shape.len() - 1];
        let inner_step = es[es.len() - 1];
        let base = view.as_ptr().cast::<T>();
        let mut scratch = if inner_step == 1 {
            Vec::new()
        } else {
            Vec::with_capacity(row_len)
        };
        crate::kernels::walk::lines(shape, [&es], |idx, at| {
            // SAFETY: `writeable`, non-overlapping (`!has_internal_overlap()`), valid bounds.
            unsafe {
                let ptr = base.offset(at[0]);
                if inner_step == 1 {
                    f(idx, std::slice::from_raw_parts_mut(ptr, row_len));
                } else {
                    scratch.clear();
                    for i in 0..row_len as isize {
                        scratch.push(*ptr.offset(i * inner_step));
                    }
                    f(idx, &mut scratch);
                    for (i, &val) in scratch.iter().enumerate() {
                        ptr.offset(i as isize * inner_step).write(val);
                    }
                }
            }
        });
        Ok(())
    }
}

fn detach_if_overlaps<'a>(
    src: &'a Array,
    out: &Array,
    allow_same_layout: bool,
) -> std::borrow::Cow<'a, Array> {
    let safe_alias = allow_same_layout && src.dtype == out.dtype && out.same_layout(src);
    if out.may_overlap(src) && !safe_alias {
        std::borrow::Cow::Owned(src.copy(Order::C))
    } else {
        std::borrow::Cow::Borrowed(src)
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

    #[test]
    fn overlap_layout_and_k_order_alloc() {
        let a = arange(12).reshape(&[3, 4]).unwrap();
        let top = a.slice(0, 0, 1, 2).unwrap();
        let bottom = a.slice(0, 2, 1, 1).unwrap();
        assert!(a.may_overlap(&top));
        assert!(!top.may_overlap(&bottom));
        assert!(a.same_layout(&a.clone()));
        assert!(!a.same_layout(&top));
        assert!(!a.has_internal_overlap());

        let row = a.slice(0, 0, 1, 1).unwrap().broadcast_to(&[3, 4]).unwrap();
        assert!(row.has_internal_overlap());

        let f_arr = Array::zeros(DType::F64, &[3, 4], Order::F).unwrap();
        let kf = Array::alloc_k_order(DType::F32, &[3, 4], &[&f_arr]).unwrap();
        assert!(kf.is_f_contiguous());

        let t_arr = a.t(); // strides [8, 32]
        let kt = Array::alloc_k_order(DType::I32, &[4, 3], &[&t_arr]).unwrap();
        assert!(kt.is_f_contiguous());

        let kc = Array::alloc_k_order(DType::I32, &[2, 3], &[]).unwrap();
        assert!(kc.is_c_contiguous());
    }

    #[test]
    fn strided_traversal_and_scalar_callbacks() {
        let a = arange(6).reshape(&[2, 3]).unwrap().t();
        let mut seen = Vec::new();
        a.for_each_strided::<i64>(|v| seen.push(v)).unwrap();
        assert_eq!(seen.len(), 6);
        assert!(a.for_each_strided::<f64>(|_| {}).is_err());

        a.for_each_strided_mut::<i64>(|v| *v *= 2).unwrap();
        assert_eq!(a.to_vec::<i64>().unwrap(), [0, 6, 2, 8, 4, 10]);

        let mut coords = Vec::new();
        a.for_each_scalar(|idx, s| coords.push((idx.to_vec(), s)))
            .unwrap();
        assert_eq!(
            coords,
            vec![
                (vec![0, 0], Scalar::I64(0)),
                (vec![0, 1], Scalar::I64(6)),
                (vec![1, 0], Scalar::I64(2)),
                (vec![1, 1], Scalar::I64(8)),
                (vec![2, 0], Scalar::I64(4)),
                (vec![2, 1], Scalar::I64(10)),
            ]
        );

        let mut ro = a.clone();
        ro.set_read_only();
        assert_eq!(
            ro.for_each_strided_mut::<i64>(|_| {}).unwrap_err(),
            Error::ReadOnly
        );
    }

    #[test]
    fn map_unary_binary_ternary_and_overlap_safety() {
        let a = arange(5);
        let b = a.map_unary::<i64, i64>(|x| x * 10).unwrap();
        assert_eq!(b.to_vec::<i64>().unwrap(), [0, 10, 20, 30, 40]);

        // In-place same layout
        let inplace = arange(5);
        inplace
            .map_unary_into::<i64, i64>(&inplace, |x| x + 1)
            .unwrap();
        assert_eq!(inplace.to_vec::<i64>().unwrap(), [1, 2, 3, 4, 5]);

        // Aliased reversed slice into forward array: must preserve original inputs cleanly
        let aliased = arange(5);
        let rev = aliased.slice(0, 4, -1, 5).unwrap();
        rev.map_unary_into::<i64, i64>(&aliased, |x| x * 2).unwrap();
        assert_eq!(aliased.to_vec::<i64>().unwrap(), [8, 6, 4, 2, 0]);

        // Broadcast binary + aliased self-add (`x = x + x[::-1]`)
        let row = Array::from_vec(vec![1i64, 2, 3], &[1, 3]).unwrap();
        let col = Array::from_vec(vec![10i64, 20], &[2, 1]).unwrap();
        let sum = row.map_binary::<i64, i64, i64>(&col, |x, y| x + y).unwrap();
        assert_eq!(sum.shape(), &[2, 3]);
        assert_eq!(sum.to_vec::<i64>().unwrap(), [11, 12, 13, 21, 22, 23]);

        let x = arange(4);
        let x_rev = x.slice(0, 3, -1, 4).unwrap();
        x.map_binary_into::<i64, i64, i64>(&x_rev, &x, |u, v| u + v)
            .unwrap();
        assert_eq!(x.to_vec::<i64>().unwrap(), [3, 3, 3, 3]);

        // 10D binary map
        let mut s10_a = [1usize; 10];
        s10_a[2] = 3;
        let mut s10_b = [1usize; 10];
        s10_b[7] = 2;
        let a10 = Array::full(DType::F64, &s10_a, Scalar::F64(2.0), Order::C).unwrap();
        let b10 = Array::full(DType::F64, &s10_b, Scalar::F64(5.0), Order::C).unwrap();
        let c10 = a10.map_binary::<f64, f64, f64>(&b10, |u, v| u * v).unwrap();
        assert_eq!(c10.ndim(), 10);
        assert_eq!(c10.len(), 6);
        assert_eq!(c10.to_vec::<f64>().unwrap(), [10.0; 6]);

        // Ternary + aliased ternary_into
        let cond = Array::from_vec(vec![1i64, 0, 1, 0], &[4]).unwrap();
        let t1 = Array::from_vec(vec![100i64, 200, 300, 400], &[4]).unwrap();
        let t2 = Array::from_scalar(Scalar::I64(-1)).unwrap();
        let selected = cond
            .map_ternary::<i64, i64, i64, i64>(&t1, &t2, |c, x, y| if c != 0 { x } else { y })
            .unwrap();
        assert_eq!(selected.to_vec::<i64>().unwrap(), [100, -1, 300, -1]);
        let t1_rev = t1.slice(0, 3, -1, 4).unwrap();
        cond.map_ternary_into::<i64, i64, i64, i64>(
            &t1_rev,
            &t2,
            &t1,
            |c, x, y| {
                if c != 0 { x } else { y }
            },
        )
        .unwrap();
        assert_eq!(t1.to_vec::<i64>().unwrap(), [400, -1, 200, -1]);
    }

    #[test]
    fn row_iterators_and_error_guards() {
        let a = arange(12).reshape(&[2, 3, 2]).unwrap();
        // Contiguous last axis
        let mut last_rows = Vec::new();
        a.for_each_row::<i64>(-1, |idx, row| last_rows.push((idx.to_vec(), row.to_vec())))
            .unwrap();
        assert_eq!(last_rows.len(), 6);
        assert_eq!(last_rows[0], (vec![0, 0], vec![0, 1]));
        assert_eq!(last_rows[5], (vec![1, 2], vec![10, 11]));

        // Non-contiguous middle axis
        let mut mid_rows = Vec::new();
        a.for_each_row::<i64>(1, |idx, row| mid_rows.push((idx.to_vec(), row.to_vec())))
            .unwrap();
        assert_eq!(
            mid_rows,
            vec![
                (vec![0, 0], vec![0, 2, 4]),
                (vec![0, 1], vec![1, 3, 5]),
                (vec![1, 0], vec![6, 8, 10]),
                (vec![1, 1], vec![7, 9, 11]),
            ]
        );

        // Mutate non-contiguous first axis & reversed slice
        a.for_each_row_mut::<i64>(0, |_idx, row| row.reverse())
            .unwrap();
        assert_eq!(
            a.to_vec::<i64>().unwrap(),
            [6, 7, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5]
        );

        let rev = arange(5);
        let rev_view = rev.slice(0, 4, -1, 5).unwrap();
        rev_view
            .for_each_row_mut::<i64>(0, |idx, row| {
                assert!(idx.is_empty());
                for (i, v) in row.iter_mut().enumerate() {
                    *v += i as i64;
                }
            })
            .unwrap();
        assert_eq!(rev.to_vec::<i64>().unwrap(), [4, 4, 4, 4, 4]);

        // Read-only rejection
        let mut ro = arange(4);
        ro.set_read_only();
        assert_eq!(
            ro.for_each_row_mut::<i64>(0, |_, _| {}).unwrap_err(),
            Error::ReadOnly
        );

        // Broadcast-axis write rejection
        let bcast_inner = Array::from_scalar(Scalar::I64(5))
            .unwrap()
            .broadcast_to(&[2, 3])
            .unwrap();
        assert_eq!(
            bcast_inner
                .for_each_row_mut::<i64>(1, |_, _| {})
                .unwrap_err(),
            Error::InvalidValue
        );
        let bcast_outer = arange(3).broadcast_to(&[2, 3]).unwrap();
        assert_eq!(
            bcast_outer
                .for_each_row_mut::<i64>(1, |_, _| {})
                .unwrap_err(),
            Error::InvalidValue
        );
    }
}
