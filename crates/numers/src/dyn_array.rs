//! An array of any element type, on a shared [`Storage`]: what `numers.Array` holds in Python.
//!
//! Every constructor checks that each element the array can reach lies inside its storage and is
//! aligned for its type, so no array, view or slice of one can point outside its memory, and the
//! memory lives as long as any array on it.

use std::sync::Arc;

use crate::array::{Error, MAX_NDIM, Result};
use crate::buffer::{ALIGN, Storage};
use crate::complex::Complex;
use crate::element::RawBool;

/// The type of the elements.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DType {
    Bool,
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    I64,
    U64,
    F32,
    F64,
    C64,
    C128,
    /// Bytes that numers stores but does not interpret: strings, dates, Python objects.
    Opaque {
        size: usize,
        align: usize,
    },
}

impl DType {
    /// Bytes per element.
    pub fn size(self) -> usize {
        match self {
            DType::Bool | DType::I8 | DType::U8 => 1,
            DType::I16 | DType::U16 => 2,
            DType::I32 | DType::U32 | DType::F32 => 4,
            DType::I64 | DType::U64 | DType::F64 | DType::C64 => 8,
            DType::C128 => 16,
            DType::Opaque { size, .. } => size,
        }
    }

    /// The alignment that elements need.
    pub fn align(self) -> usize {
        match self {
            DType::C64 => 4,
            DType::C128 => 8,
            DType::Opaque { align, .. } => align,
            other => other.size(),
        }
    }

    /// NumPy's name for it.
    pub fn name(self) -> &'static str {
        match self {
            DType::Bool => "bool",
            DType::I8 => "int8",
            DType::U8 => "uint8",
            DType::I16 => "int16",
            DType::U16 => "uint16",
            DType::I32 => "int32",
            DType::U32 => "uint32",
            DType::I64 => "int64",
            DType::U64 => "uint64",
            DType::F32 => "float32",
            DType::F64 => "float64",
            DType::C64 => "complex64",
            DType::C128 => "complex128",
            DType::Opaque { .. } => "void",
        }
    }

    /// Opaque elements of `size` bytes, aligned to `align` (a power of two, at most [`ALIGN`]).
    pub fn opaque(size: usize, align: usize) -> Result<Self> {
        if !align.is_power_of_two() || align > ALIGN || !size.is_multiple_of(align) {
            return Err(Error::InvalidValue);
        }
        Ok(DType::Opaque { size, align })
    }
}

/// A Rust type that is the element type of a [`DType`].
pub trait Item: Copy + Send + Sync + 'static {
    const DTYPE: DType;
}

macro_rules! items {
    ($($t:ty => $d:ident),*) => { $(impl Item for $t { const DTYPE: DType = DType::$d; })* };
}
items!(RawBool => Bool, i8 => I8, u8 => U8, i16 => I16, u16 => U16, i32 => I32, u32 => U32,
       i64 => I64, u64 => U64, f32 => F32, f64 => F64, Complex<f32> => C64, Complex<f64> => C128);

/// The order of the elements in memory for a new array.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Order {
    /// Row-major: the last axis is contiguous.
    C,
    /// Column-major: the first axis is contiguous.
    F,
}

/// An array of `dtype` elements somewhere in a shared [`Storage`].
#[derive(Clone, Debug)]
pub struct DynArray {
    storage: Arc<Storage>,
    /// Bytes from the start of the storage to the element at index `[0, 0, ...]`.
    offset: usize,
    dtype: DType,
    ndim: usize,
    shape: [usize; MAX_NDIM],
    /// In bytes.
    strides: [isize; MAX_NDIM],
    writeable: bool,
}

impl DynArray {
    /// An array on `storage`, after checking that every element it reaches is inside and aligned.
    pub fn new(
        storage: Arc<Storage>,
        offset: usize,
        dtype: DType,
        shape: &[usize],
        strides: &[isize],
        writeable: bool,
    ) -> Result<Self> {
        if shape.len() > MAX_NDIM {
            return Err(Error::TooManyDims(shape.len()));
        }
        if shape.len() != strides.len() {
            return Err(Error::ShapeMismatch);
        }
        check_bounds(&storage, offset, dtype, shape, strides)?;
        let (mut s, mut t) = ([1; MAX_NDIM], [0; MAX_NDIM]);
        s[..shape.len()].copy_from_slice(shape);
        t[..shape.len()].copy_from_slice(strides);
        Ok(DynArray {
            storage,
            offset,
            dtype,
            ndim: shape.len(),
            shape: s,
            strides: t,
            writeable,
        })
    }

    /// Zeros of `dtype` in a new storage, laid out in `order`.
    pub fn zeros(dtype: DType, shape: &[usize], order: Order) -> Result<Self> {
        let count = crate::array::count(shape).ok_or(Error::InvalidValue)?;
        let bytes = count
            .checked_mul(dtype.size())
            .filter(|&b| b <= isize::MAX as usize);
        let storage = Arc::new(Storage::zeroed(bytes.ok_or(Error::InvalidValue)?));
        let strides = contiguous_strides(shape, dtype.size(), order);
        Self::new(storage, 0, dtype, shape, &strides[..shape.len()], true)
    }

    /// The elements of `data` in row-major order, without copying them.
    pub fn from_vec<T: Item>(data: Vec<T>, shape: &[usize]) -> Result<Self> {
        let need = crate::array::count(shape).unwrap_or(usize::MAX);
        if need != data.len() {
            return Err(Error::LengthMismatch {
                data: data.len(),
                shape: need,
            });
        }
        let storage = Arc::new(Storage::from_vec(data));
        let strides = contiguous_strides(shape, T::DTYPE.size(), Order::C);
        Self::new(storage, 0, T::DTYPE, shape, &strides[..shape.len()], true)
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    pub fn ndim(&self) -> usize {
        self.ndim
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape[..self.ndim]
    }

    /// In bytes, as in NumPy.
    pub fn strides(&self) -> &[isize] {
        &self.strides[..self.ndim]
    }

    /// Number of elements.
    pub fn len(&self) -> usize {
        self.shape().iter().product()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn storage(&self) -> &Arc<Storage> {
        &self.storage
    }

    /// Bytes from the start of the storage to the first element.
    pub fn offset(&self) -> usize {
        self.offset
    }

    pub fn is_writeable(&self) -> bool {
        self.writeable
    }

    /// Makes the array read-only. There is no way back: others may rely on it not changing.
    pub fn set_read_only(&mut self) {
        self.writeable = false;
    }

    /// The address of the element at index `[0, 0, ...]`.
    pub fn as_ptr(&self) -> *mut u8 {
        // SAFETY: `new` checked that the offset is inside the storage, or at its end if empty.
        unsafe { self.storage.as_ptr().add(self.offset) }
    }

    pub fn is_c_contiguous(&self) -> bool {
        is_contiguous(self.shape(), self.strides(), self.dtype.size(), Order::C)
    }

    pub fn is_f_contiguous(&self) -> bool {
        is_contiguous(self.shape(), self.strides(), self.dtype.size(), Order::F)
    }

    /// Another array on the same storage, `delta` bytes further on, with its own shape and
    /// strides, as `numpy.lib.stride_tricks.as_strided`, but checked.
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

    /// The axes in the order `perm` gives. Nothing is copied.
    pub fn permute(&self, perm: &[usize]) -> Result<Self> {
        let n = self.ndim;
        let mut seen = [false; MAX_NDIM];
        if perm.len() != n
            || perm
                .iter()
                .any(|&p| p >= n || std::mem::replace(&mut seen[p], true))
        {
            return Err(Error::NotAPermutation);
        }
        let shape: Vec<_> = perm.iter().map(|&p| self.shape[p]).collect();
        let strides: Vec<_> = perm.iter().map(|&p| self.strides[p]).collect();
        self.view(0, &shape, &strides)
    }

    /// The axes in reverse order. Nothing is copied.
    pub fn t(&self) -> Self {
        let perm: Vec<_> = (0..self.ndim).rev().collect();
        self.permute(&perm).expect("a reversal is a permutation")
    }

    /// Elements `start, start + step, ...` along `axis`, `len` of them. Nothing is copied.
    pub fn slice(&self, axis: usize, start: usize, step: isize, len: usize) -> Result<Self> {
        if axis >= self.ndim {
            return Err(Error::AxisOutOfRange {
                axis,
                ndim: self.ndim,
            });
        }
        let n = self.shape[axis];
        let last = len
            .checked_sub(1)
            .map(|k| start as isize + k as isize * step);
        if len > 0 && (start >= n || last.is_none_or(|l| l < 0 || l >= n as isize)) {
            return Err(Error::IndexOutOfRange {
                index: last.unwrap_or(start as isize),
                len: n,
            });
        }
        let (mut shape, mut strides) = (self.shape, self.strides);
        shape[axis] = len;
        strides[axis] *= step;
        let delta = if len > 0 {
            start as isize * self.strides[axis]
        } else {
            0
        };
        self.view(delta, &shape[..self.ndim], &strides[..self.ndim])
    }

    /// The elements in row-major order with `shape`, as `numpy.reshape`, without copying:
    /// `None` if that needs a copy.
    // ponytail: only C-contiguous arrays; NumPy's _attempt_nocopy_reshape also splits and joins
    // axes of strided ones, port it if copies show up in profiles.
    pub fn reshape(&self, shape: &[usize]) -> Option<Self> {
        if crate::array::count(shape)? != self.len() || !self.is_c_contiguous() {
            return None;
        }
        let strides = contiguous_strides(shape, self.dtype.size(), Order::C);
        self.view(0, shape, &strides[..shape.len()]).ok()
    }

    /// The elements of `T` and their strides, counted in elements, for the kernels in
    /// `numers::raw`. `None` if the elements are not `T`.
    pub fn as_raw<T: Item>(&self) -> Option<(*const T, [isize; MAX_NDIM])> {
        (self.dtype == T::DTYPE)
            .then(|| (self.as_ptr().cast_const().cast(), self.element_strides()))
    }

    /// As [`DynArray::as_raw`], to write. `None` if the array is read-only too.
    ///
    /// Writing through the pointer is up to the caller: other arrays may share the storage.
    pub fn as_raw_mut<T: Item>(&self) -> Option<(*mut T, [isize; MAX_NDIM])> {
        let (ptr, strides) = self.as_raw::<T>()?;
        self.writeable.then_some((ptr.cast_mut(), strides))
    }

    /// Strides in elements. Exact, since `new` checked the alignment.
    pub fn element_strides(&self) -> [isize; MAX_NDIM] {
        let size = self.dtype.size().max(1) as isize;
        self.strides.map(|s| s / size)
    }

    /// The elements as `T` in row-major order, copied.
    pub fn to_vec<T: Item>(&self) -> Option<Vec<T>> {
        if self.dtype != T::DTYPE {
            return None;
        }
        let copy = self.copy(Order::C);
        let n = copy.len();
        // SAFETY: `copy` holds `n` contiguous, initialized, aligned `T`s that nothing else sees.
        Some(unsafe { std::slice::from_raw_parts(copy.as_ptr().cast::<T>(), n).to_vec() })
    }

    /// A copy in a new storage, laid out in `order`.
    pub fn copy(&self, order: Order) -> Self {
        let out = Self::zeros(self.dtype, self.shape(), order).expect("the same size as self");
        let strides = self.element_strides();
        let copy = match order {
            Order::C => crate::shape::copy_strided_c,
            Order::F => crate::shape::copy_strided_f,
        };
        // SAFETY: `new` checked every element of `self`; `out` is new, contiguous and as big.
        unsafe {
            copy(
                self.shape(),
                self.as_ptr(),
                &strides[..self.ndim],
                out.as_ptr(),
                self.dtype.size(),
            )
        };
        out
    }

    /// The elements as a mutable slice, if this array alone sees its storage and it is
    /// contiguous in row-major order. Safe: nobody else can read or write them meanwhile.
    pub fn as_mut_slice<T: Item>(&mut self) -> Option<&mut [T]> {
        if self.dtype != T::DTYPE || !self.writeable || !self.is_c_contiguous() {
            return None;
        }
        let n = self.len();
        let storage = Arc::get_mut(&mut self.storage)?;
        if storage.exports() > 0 {
            return None;
        }
        // SAFETY: unique storage, no exports, `n` aligned elements from the offset, checked in `new`.
        Some(unsafe { std::slice::from_raw_parts_mut(storage.as_ptr().add(self.offset).cast(), n) })
    }
}

/// Strides, in bytes, of a contiguous array.
pub fn contiguous_strides(shape: &[usize], size: usize, order: Order) -> [isize; MAX_NDIM] {
    let mut strides = [0; MAX_NDIM];
    if shape.contains(&0) {
        return strides; // as NumPy 2 lays out an empty array
    }
    let mut step = size as isize;
    let mut set = |i: usize| {
        strides[i] = step;
        step = step.saturating_mul(shape[i].max(1) as isize);
    };
    match order {
        Order::C => (0..shape.len()).rev().for_each(&mut set),
        Order::F => (0..shape.len()).for_each(&mut set),
    }
    strides
}

/// Whether the layout is contiguous in `order`, as NumPy's flags say: axes of length 1 have any
/// stride, and an empty array is contiguous.
fn is_contiguous(shape: &[usize], strides: &[isize], size: usize, order: Order) -> bool {
    if shape.contains(&0) {
        return true;
    }
    let mut step = size as isize;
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

/// Every element in bounds and aligned, or an error.
fn check_bounds(
    storage: &Storage,
    offset: usize,
    dtype: DType,
    shape: &[usize],
    strides: &[isize],
) -> Result<()> {
    let bad = Err(Error::InvalidValue);
    let size = dtype.size();
    let align = dtype.align();
    if offset > storage.len()
        || !(storage.as_ptr() as usize)
            .wrapping_add(offset)
            .is_multiple_of(align)
    {
        return bad;
    }
    if shape.contains(&0) {
        return Ok(());
    }
    let (mut low, mut high) = (offset as isize, offset as isize);
    for (&n, &s) in shape.iter().zip(strides) {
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

    fn arange(n: usize) -> DynArray {
        DynArray::from_vec((0..n as i64).collect::<Vec<_>>(), &[n]).unwrap()
    }

    #[test]
    fn views_share_and_outlive() {
        let a = arange(12).reshape(&[3, 4]).unwrap();
        let col = a.slice(1, 1, 2, 2).unwrap(); // a[:, 1::2]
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
        let r = a.slice(0, 4, -1, 5).unwrap(); // a[::-1]
        assert_eq!(r.to_vec::<i64>().unwrap(), [4, 3, 2, 1, 0]);
        let r2 = r.slice(0, 3, -2, 2).unwrap(); // a[::-1][3::-2]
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
        assert!(a.view(4, &[1], &[8]).is_err()); // misaligned
        assert!(a.view(0, &[3], &[isize::MAX]).is_err());
        assert!(a.view(48, &[0], &[8]).is_ok()); // empty at the end
        assert!(a.view(0, &[usize::MAX], &[0]).is_ok()); // broadcast, every element the first
    }

    #[test]
    fn zeros_and_orders() {
        let f = DynArray::zeros(DType::F32, &[2, 3], Order::F).unwrap();
        assert_eq!(f.strides(), &[4, 8]);
        assert!(f.is_f_contiguous() && !f.is_c_contiguous());
        assert_eq!(f.to_vec::<f32>().unwrap(), [0.0; 6]);
        assert!(f.to_vec::<f64>().is_none());
        let e = DynArray::zeros(DType::C128, &[0, 5], Order::C).unwrap();
        assert!(e.is_empty() && e.is_c_contiguous() && e.is_f_contiguous());
        assert!(DynArray::zeros(DType::U8, &[usize::MAX, 2], Order::C).is_err());
    }

    #[test]
    fn writes_need_permission() {
        let mut a = DynArray::from_vec(vec![1.0f64, 2.0, 3.0], &[3]).unwrap();
        a.as_mut_slice::<f64>().unwrap()[1] = 20.0;
        let view = a.clone();
        assert!(a.as_mut_slice::<f64>().is_none()); // shared
        drop(view);
        a.storage().retain_export();
        assert!(a.as_mut_slice::<f64>().is_none()); // exported
        a.storage().release();
        let (ptr, strides) = a.as_raw_mut::<f64>().unwrap();
        // SAFETY: element 2 exists and nobody else is using the storage.
        unsafe { ptr.offset(2 * strides[0]).write(30.0) };
        assert_eq!(a.to_vec::<f64>().unwrap(), [1.0, 20.0, 30.0]);
        a.set_read_only();
        assert!(a.as_raw_mut::<f64>().is_none());
        assert!(a.as_mut_slice::<f64>().is_none());
    }

    #[test]
    fn reshape_only_without_copy() {
        let a = arange(6);
        let m = a.reshape(&[2, 3]).unwrap();
        assert!(m.t().reshape(&[6]).is_none()); // F order: would need a copy in C order
        assert_eq!(
            m.reshape(&[3, 2]).unwrap().to_vec::<i64>().unwrap(),
            [0, 1, 2, 3, 4, 5]
        );
        assert!(m.slice(1, 0, 2, 2).unwrap().reshape(&[4]).is_none());
        assert!(a.reshape(&[4]).is_none());
        assert!(m.permute(&[0, 0]).is_err());
    }

    #[test]
    fn opaque_bytes() {
        let d = DType::opaque(24, 8).unwrap();
        assert!(DType::opaque(3, 2).is_err() && DType::opaque(8, 3).is_err());
        let a = DynArray::zeros(d, &[4], Order::C).unwrap();
        assert_eq!(a.strides(), &[24]);
        assert_eq!(a.copy(Order::C).len(), 4);
    }
}
