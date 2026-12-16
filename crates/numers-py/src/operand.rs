//! The arguments of an operation: arrays, NumPy scalars and Python numbers.

use std::ffi::{c_int, c_long};
use std::mem::size_of;
use std::ptr::null;

use numers::raw::{self, RawBool, broadcast_strides};
use numers::{Cast, MAX_NDIM};
use numpy::npyffi::{NPY_ARRAY_ALIGNED, NPY_TYPES, PY_ARRAY_API, PyArrayObject_fields};
use pyo3::ffi::{self, PyObject};
use pyo3::prelude::*;

use crate::array::{Types, fields};

/// The element types that run in Rust, smaller ones first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Kind {
    Bool,
    U8,
    I8,
    U16,
    I16,
    U32,
    I32,
    U64,
    I64,
    F32,
    F64,
}
use Kind::*;

/// Evaluates `$body` with `$t` as the Rust type of `$kind`.
macro_rules! with_type {
    ($kind:expr, $t:ident => $body:expr) => {
        with_type!(@ $kind, $t => $body; Bool RawBool, U8 u8, I8 i8, U16 u16, I16 i16, U32 u32,
                   I32 i32, U64 u64, I64 i64, F32 f32, F64 f64)
    };
    (@ $kind:expr, $t:ident => $body:expr; $($k:ident $ty:ty),*) => {
        match $kind { $($crate::operand::Kind::$k => { type $t = $ty; $body })* }
    };
}

pub(crate) use with_type;

const LONG_IS_64: bool = size_of::<c_long>() == 8;

/// The byte order mark of a non-native dtype.
pub const SWAPPED: u8 = if cfg!(target_endian = "little") {
    b'>'
} else {
    b'<'
};

/// NumPy's type number for `both`, the common type of `a` and `b`: the wider one keeps its own
/// number (`long long` stays `long long`, `long` stays `long` on Windows), a type neither has gets
/// the usual one. `None` for one type under two numbers, where NumPy has rules of its own.
pub fn common_number(
    (k1, n1): (Kind, c_int),
    (k2, n2): (Kind, c_int),
    both: Kind,
) -> Option<c_int> {
    match (both == k1, both == k2) {
        (true, true) => (n1 == n2).then_some(n1),
        (true, false) => Some(n1),
        (false, true) => Some(n2),
        (false, false) => Some(both.type_num()),
    }
}

impl Kind {
    /// The type of positions, `numpy.intp`.
    pub const POSITION: Kind = if size_of::<usize>() == 8 { I64 } else { I32 };

    pub fn from_type_num(n: c_int) -> Option<Kind> {
        // In the order of NPY_TYPES, from NPY_BOOL to NPY_DOUBLE.
        const KINDS: [Kind; 13] = [
            Bool,
            I8,
            U8,
            I16,
            U16,
            I32,
            U32,
            if LONG_IS_64 { I64 } else { I32 },
            if LONG_IS_64 { U64 } else { U32 },
            I64,
            U64,
            F32,
            F64,
        ];
        KINDS.get(usize::try_from(n).ok()?).copied()
    }

    /// The type NumPy's promotion gives: the first of C's types with that size, so `int` before
    /// `long` (both 32 bits on Windows) and `long` before `long long` (both 64 bits on Linux).
    pub fn type_num(self) -> c_int {
        let t = match self {
            Bool => NPY_TYPES::NPY_BOOL,
            I8 => NPY_TYPES::NPY_BYTE,
            U8 => NPY_TYPES::NPY_UBYTE,
            I16 => NPY_TYPES::NPY_SHORT,
            U16 => NPY_TYPES::NPY_USHORT,
            I32 => NPY_TYPES::NPY_INT,
            U32 => NPY_TYPES::NPY_UINT,
            I64 if LONG_IS_64 => NPY_TYPES::NPY_LONG,
            U64 if LONG_IS_64 => NPY_TYPES::NPY_ULONG,
            I64 => NPY_TYPES::NPY_LONGLONG,
            U64 => NPY_TYPES::NPY_ULONGLONG,
            F32 => NPY_TYPES::NPY_FLOAT,
            F64 => NPY_TYPES::NPY_DOUBLE,
        };
        t as c_int
    }

    pub fn size(self) -> usize {
        with_type!(self, T => size_of::<T>())
    }

    pub fn is_float(self) -> bool {
        self >= F32
    }

    /// The float type that NumPy picks for it next to `float32`.
    pub fn as_float(self) -> Kind {
        self.to_float().unwrap_or(F32)
    }

    /// The type in which NumPy sums it.
    pub fn sum(self) -> Kind {
        match self {
            F32 | F64 => self,
            U8 | U16 | U32 | U64 => U64,
            _ => I64,
        }
    }

    fn is_signed(self) -> bool {
        matches!(self, I8 | I16 | I32 | I64)
    }

    /// The type that holds the values of both, as `numpy.promote_types` defines it.
    pub fn promote(self, other: Kind) -> Kind {
        let (small, big) = (self.min(other), self.max(other));
        match (small, big) {
            _ if small == big || small == Bool => big,
            (_, F32) if small.size() > 2 => F64,
            (_, F32 | F64) => big,
            _ if small.is_signed() == big.is_signed() => big,
            // Signed wins if it is wider. Otherwise both need the next wider signed type.
            _ if big.is_signed() && big.size() > small.size() => big,
            _ => match big.size() {
                1 => I16,
                2 => I32,
                4 => I64,
                _ => F64,
            },
        }
    }

    /// The type in which NumPy computes `sqrt` and the like. `None` stands for `float16`.
    pub fn to_float(self) -> Option<Kind> {
        match self {
            Bool | I8 | U8 => None,
            I16 | U16 | F32 => Some(F32),
            _ => Some(F64),
        }
    }
}

/// How the type of an operand takes part in the choice of the common type.
#[derive(Clone, Copy, PartialEq)]
pub enum Weight {
    /// Arrays and NumPy scalars have a type.
    Typed,
    /// Python's `int` and `float` adapt to the arrays next to them.
    Int(i64),
    Float(f64),
}

pub struct Operand {
    pub kind: Kind,
    pub type_num: c_int,
    pub weight: Weight,
    pub ndim: usize,
    pub shape: [usize; MAX_NDIM],
    /// In bytes.
    pub strides: [isize; MAX_NDIM],
    /// Null if the operand is the one element in `value`.
    data: *const u8,
    value: u64,
    /// Owns `data` after a conversion.
    _buffer: Vec<u64>,
}

impl Operand {
    /// `None` if NumPy has to deal with this object.
    pub unsafe fn new(py: Python<'_>, t: &Types, obj: *mut PyObject) -> Option<Operand> {
        unsafe {
            if let Some(f) = fields(t, obj) {
                return Operand::from_array(f);
            }
            // Exactly `float` and `int`: np.float64 is a subclass of float but has a type.
            // Their value is in `value` too, as F64 or I64, for readers that do not settle them.
            if ffi::PyFloat_CheckExact(obj) != 0 {
                let v = ffi::PyFloat_AsDouble(obj);
                let mut x = Operand::scalar(F64, Weight::Float(v));
                x.value = v.to_bits();
                return Some(x);
            }
            if ffi::PyLong_CheckExact(obj) != 0 {
                let mut overflow = 0;
                let v = ffi::PyLong_AsLongLongAndOverflow(obj, &mut overflow);
                if overflow != 0 {
                    return None;
                }
                let mut x = Operand::scalar(I64, Weight::Int(v));
                x.value = v as u64;
                return Some(x);
            }
            if ffi::PyBool_Check(obj) != 0 {
                let mut x = Operand::scalar(Bool, Weight::Typed);
                x.value = (obj == ffi::Py_True()) as u64;
                return Some(x);
            }
            let ty = ffi::Py_TYPE(obj);
            let n = t.scalars.iter().position(|&s| s == ty)? as c_int;
            let mut x = Operand::scalar(Kind::from_type_num(n)?, Weight::Typed);
            x.type_num = n;
            PY_ARRAY_API.PyArray_ScalarAsCtype(py, obj, (&raw mut x.value).cast());
            Some(x)
        }
    }

    pub unsafe fn from_array(f: &PyArrayObject_fields) -> Option<Operand> {
        unsafe {
            let descr = &(*f.descr).fields;
            let ndim = f.nd as usize;
            if f.flags & NPY_ARRAY_ALIGNED == 0
                || descr.byteorder as u8 == SWAPPED
                || ndim > MAX_NDIM
            {
                return None;
            }
            let mut x = Operand::scalar(Kind::from_type_num(descr.type_num)?, Weight::Typed);
            x.type_num = descr.type_num;
            x.data = f.data.cast();
            x.ndim = ndim;
            for i in 0..ndim {
                x.shape[i] = *f.dimensions.add(i) as usize;
                x.strides[i] = *f.strides.add(i);
                if x.strides[i] % x.kind.size() as isize != 0 && x.shape[i] > 1 {
                    return None; // a field of a structured array
                }
            }
            Some(x)
        }
    }

    fn scalar(kind: Kind, weight: Weight) -> Operand {
        Operand {
            kind,
            type_num: kind.type_num(),
            weight,
            ndim: 0,
            shape: [1; MAX_NDIM],
            strides: [0; MAX_NDIM],
            data: null(),
            value: 0,
            _buffer: Vec::new(),
        }
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape[..self.ndim]
    }

    pub fn data(&self) -> *const u8 {
        if self.data.is_null() {
            (&raw const self.value).cast()
        } else {
            self.data
        }
    }

    /// Gives a Python number the type of the arrays next to it. `None` if it does not fit, or not
    /// without a warning.
    pub fn settle(&mut self, kind: Kind) -> Option<()> {
        let slot = &raw mut self.value;
        // SAFETY: `value` is large and aligned enough for every type.
        unsafe {
            match (self.weight, kind) {
                (Weight::Typed, _) => return Some(()),
                (Weight::Float(v), F64) => slot.cast::<f64>().write(v),
                (Weight::Float(v), F32) => {
                    let x = v as f32;
                    if !(x.is_normal() || x as f64 == v || v.is_nan()) {
                        return None;
                    }
                    slot.cast::<f32>().write(x);
                }
                (Weight::Float(_), _) | (Weight::Int(_), Bool) => return None,
                (Weight::Int(v), F32 | F64) => {
                    if v.unsigned_abs() > 1 << 53 {
                        return None;
                    }
                    if kind == F64 {
                        slot.cast::<f64>().write(v as f64);
                    } else {
                        slot.cast::<f32>().write(v as f32);
                    }
                }
                (Weight::Int(v), I64) => slot.cast::<i64>().write(v),
                (Weight::Int(v), U64) => slot.cast::<u64>().write(v.try_into().ok()?),
                (Weight::Int(v), I32) => slot.cast::<i32>().write(v.try_into().ok()?),
                (Weight::Int(v), U32) => slot.cast::<u32>().write(v.try_into().ok()?),
                (Weight::Int(v), I16) => slot.cast::<i16>().write(v.try_into().ok()?),
                (Weight::Int(v), U16) => slot.cast::<u16>().write(v.try_into().ok()?),
                (Weight::Int(v), I8) => slot.cast::<i8>().write(v.try_into().ok()?),
                (Weight::Int(v), U8) => slot.cast::<u8>().write(v.try_into().ok()?),
            }
        }
        self.kind = kind;
        self.weight = Weight::Typed;
        Some(())
    }

    /// Converts the elements to another type.
    ///
    /// ponytail: converts the whole array at once, in blocks it would need less memory.
    pub unsafe fn convert(&mut self, to: Kind) {
        if self.kind != to {
            unsafe { self.copy(to) }
        }
    }

    /// Turns the operand into one row of its elements in row-major order.
    pub unsafe fn flatten(&mut self) {
        let size = self.kind.size() as isize;
        let (mut count, mut contiguous) = (1, true);
        for i in (0..self.ndim).rev() {
            contiguous &= self.shape[i] == 1 || self.strides[i] == size * count as isize;
            count *= self.shape[i];
        }
        if !contiguous && count > 0 {
            unsafe { self.copy(self.kind) }
        }
        (self.ndim, self.shape, self.strides) = (1, [1; MAX_NDIM], [0; MAX_NDIM]);
        (self.shape[0], self.strides[0]) = (count, size);
    }

    /// Copies the elements, with another type, to a buffer in row-major order.
    unsafe fn copy(&mut self, to: Kind) {
        let shape = self.shape();
        let count: usize = shape.iter().product();
        let mut strides = [0isize; MAX_NDIM];
        let mut step = 1;
        for i in (0..self.ndim).rev() {
            strides[i] = step;
            step *= shape[i] as isize;
        }
        let mut buffer: Vec<u64> = Vec::new();
        let mut value = 0u64;
        let out: *mut u8 = if self.data.is_null() {
            (&raw mut value).cast()
        } else {
            buffer = Vec::with_capacity((count * to.size()).div_ceil(8).max(1));
            buffer.as_mut_ptr().cast()
        };
        with_type!(self.kind, A => with_type!(to, O => unsafe {
            let from = self.elements(shape);
            raw::unary::<A, O>(
                shape,
                (self.data().cast(), &from[..shape.len()]),
                (out.cast(), &strides[..shape.len()]),
                <A as Cast<O>>::cast,
            )
        }));
        if self.data.is_null() {
            self.value = value;
        } else {
            self.data = buffer.as_ptr().cast();
            self._buffer = buffer;
            self.strides = strides.map(|s| s * to.size() as isize);
        }
        self.kind = to;
    }

    /// Strides in elements that walk this operand as if it had `shape`, to which it broadcasts.
    pub fn elements(&self, shape: &[usize]) -> [isize; MAX_NDIM] {
        let size = self.kind.size() as isize;
        broadcast_strides(self.shape(), &self.strides[..self.ndim], shape)
            .expect("broadcasts")
            .map(|s| s / size)
    }

    /// The first byte of the operand and the one after its last.
    pub fn extent(&self) -> (usize, usize) {
        let (mut lo, mut hi) = (
            self.data() as usize,
            self.data() as usize + self.kind.size(),
        );
        for (&n, &s) in self.shape().iter().zip(&self.strides) {
            let span = s * (n as isize - 1).max(0);
            if span < 0 {
                lo = lo.wrapping_add_signed(span);
            } else {
                hi = hi.wrapping_add_signed(span);
            }
        }
        (lo, hi)
    }
}
