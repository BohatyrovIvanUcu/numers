//! `numers.native.Array`: an array on numers' own memory, not a `numpy.ndarray`.
//!
//! NumPy sees it through the buffer protocol and `__array_interface__`, both without a copy, and
//! `wrap` takes a NumPy array in without a copy. What is not written here in Rust,
//! `numers/native.py` does through NumPy, on views of the same memory.

use std::ffi::{CStr, c_int, c_void};
use std::ptr::NonNull;
use std::sync::Arc;

use numers::{DType, DynArray, Order, Storage};
use numpy::npyffi::{NPY_ARRAY_WRITEABLE, NPY_TYPES};
use pyo3::exceptions::{PyBufferError, PyTypeError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use crate::array::types;
use crate::operand::Kind;

/// The element type of a [`NativeArray`]: `numers.native.dtype`.
#[pyclass(name = "dtype", module = "numers.native", frozen, from_py_object)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct PyDType(pub DType);

const NPY_CFLOAT: c_int = NPY_TYPES::NPY_CFLOAT as c_int;
const NPY_CDOUBLE: c_int = NPY_TYPES::NPY_CDOUBLE as c_int;

/// The dtype of NumPy's type number, if numers keeps that type.
fn from_type_num(n: c_int) -> Option<DType> {
    Some(match n {
        NPY_CFLOAT => DType::C64,
        NPY_CDOUBLE => DType::C128,
        _ => match Kind::from_type_num(n)? {
            Kind::Bool => DType::Bool,
            Kind::I8 => DType::I8,
            Kind::U8 => DType::U8,
            Kind::I16 => DType::I16,
            Kind::U16 => DType::U16,
            Kind::I32 => DType::I32,
            Kind::U32 => DType::U32,
            Kind::I64 => DType::I64,
            Kind::U64 => DType::U64,
            Kind::F32 => DType::F32,
            Kind::F64 => DType::F64,
        },
    })
}

const LONG_64: bool = std::mem::size_of::<std::ffi::c_long>() == 8;

/// The format of the buffer protocol, which is also how `__array_interface__` spells it.
fn formats(d: DType) -> Option<(&'static CStr, &'static str)> {
    let little = cfg!(target_endian = "little");
    Some(match d {
        DType::Bool => (c"?", "|b1"),
        DType::I8 => (c"b", "|i1"),
        DType::U8 => (c"B", "|u1"),
        DType::I16 => (c"h", if little { "<i2" } else { ">i2" }),
        DType::U16 => (c"H", if little { "<u2" } else { ">u2" }),
        DType::I32 => (c"i", if little { "<i4" } else { ">i4" }),
        DType::U32 => (c"I", if little { "<u4" } else { ">u4" }),
        // NumPy's int64 is C's long where that has 64 bits, and "q" would read as long long.
        DType::I64 => (
            if LONG_64 { c"l" } else { c"q" },
            if little { "<i8" } else { ">i8" },
        ),
        DType::U64 => (
            if LONG_64 { c"L" } else { c"Q" },
            if little { "<u8" } else { ">u8" },
        ),
        DType::F32 => (c"f", if little { "<f4" } else { ">f4" }),
        DType::F64 => (c"d", if little { "<f8" } else { ">f8" }),
        DType::C64 => (c"Zf", if little { "<c8" } else { ">c8" }),
        DType::C128 => (c"Zd", if little { "<c16" } else { ">c16" }),
        DType::Opaque { .. } => return None,
    })
}

#[pymethods]
impl PyDType {
    /// `numers.native.dtype(x)` for anything `numpy.dtype` takes, or one of ours.
    #[new]
    fn new(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<Self> {
        if let Ok(d) = obj.cast::<PyDType>() {
            return Ok(*d.get());
        }
        let numpy = py.import("numpy")?.getattr("dtype")?.call1((obj,))?;
        let num: c_int = numpy.getattr("num")?.extract()?;
        let native = numpy.getattr("isnative")?.extract::<bool>()?;
        match from_type_num(num) {
            Some(d) if native => Ok(PyDType(d)),
            _ => Err(PyTypeError::new_err(format!(
                "numers does not keep {} yet",
                numpy.repr()?
            ))),
        }
    }

    #[getter]
    fn name(&self) -> &'static str {
        self.0.name()
    }

    #[getter]
    fn itemsize(&self) -> usize {
        self.0.size()
    }

    #[getter]
    fn alignment(&self) -> usize {
        self.0.align()
    }

    /// As NumPy spells it: `'<f8'`.
    #[getter]
    fn str(&self) -> &'static str {
        formats(self.0).map_or("|V", |f| f.1)
    }

    /// The same type as a `numpy.dtype`.
    #[allow(clippy::wrong_self_convention)] // a Python method: PyO3 passes `&self`
    fn to_numpy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        py.import("numpy")?.getattr("dtype")?.call1((self.name(),))
    }

    /// The scalar type, such as `numpy.float64`.
    #[getter]
    fn r#type<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.to_numpy(py)?.getattr("type")
    }

    #[getter]
    fn kind<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.to_numpy(py)?.getattr("kind")
    }

    #[getter]
    fn char<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.to_numpy(py)?.getattr("char")
    }

    /// Equal to whatever names the same type: another dtype, `'float64'`, `numpy.float64`.
    fn __eq__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> bool {
        PyDType::new(py, other).is_ok_and(|o| o == *self)
    }

    /// The hash of the `numpy.dtype`, since the two are equal.
    fn __hash__(&self, py: Python<'_>) -> PyResult<isize> {
        self.to_numpy(py)?.hash()
    }

    fn __repr__(&self) -> String {
        format!("dtype('{}')", self.0.name())
    }

    fn __str__(&self) -> &'static str {
        self.0.name()
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<(Bound<'py, PyAny>, (&'static str,))> {
        Ok((py.get_type::<PyDType>().into_any(), (self.0.name(),)))
    }
}

/// `numers.native.Array`
#[pyclass(name = "Array", module = "numers.native", from_py_object)]
#[derive(Clone)]
pub struct NativeArray {
    pub inner: DynArray,
}

/// What a buffer export keeps alive until it is released: the shape and strides it points to.
struct Exported {
    shape: Vec<ffi::Py_ssize_t>,
    strides: Vec<ffi::Py_ssize_t>,
}

#[pymethods]
impl NativeArray {
    #[getter]
    fn shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.inner.shape())
    }

    #[getter]
    fn ndim(&self) -> usize {
        self.inner.ndim()
    }

    #[getter]
    fn size(&self) -> usize {
        self.inner.len()
    }

    #[getter]
    fn dtype(&self) -> PyDType {
        PyDType(self.inner.dtype())
    }

    #[getter]
    fn strides<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.inner.strides())
    }

    #[getter]
    fn itemsize(&self) -> usize {
        self.inner.dtype().size()
    }

    #[getter]
    fn nbytes(&self) -> usize {
        self.inner.len() * self.inner.dtype().size()
    }

    #[getter(T)]
    fn transposed(&self) -> Self {
        NativeArray {
            inner: self.inner.t(),
        }
    }

    fn __len__(&self) -> PyResult<usize> {
        match self.inner.shape().first() {
            Some(&n) => Ok(n),
            None => Err(PyTypeError::new_err("len() of unsized object")),
        }
    }

    /// Whether the array may be written. Like NumPy, a read-only array stays read-only.
    #[getter]
    fn writeable(&self) -> bool {
        self.inner.is_writeable()
    }

    #[setter]
    fn set_writeable(&mut self, on: bool) -> PyResult<()> {
        match (on, self.inner.is_writeable()) {
            (false, _) => {
                self.inner.set_read_only();
                Ok(())
            }
            (true, true) => Ok(()),
            (true, false) => Err(PyValueError::new_err(
                "cannot set WRITEABLE flag to True of this array",
            )),
        }
    }

    #[getter]
    fn c_contiguous(&self) -> bool {
        self.inner.is_c_contiguous()
    }

    #[getter]
    fn f_contiguous(&self) -> bool {
        self.inner.is_f_contiguous()
    }

    /// Whether `self` and `other` are on the same storage, the cheap half of
    /// `numpy.may_share_memory`.
    fn _same_storage(&self, other: &NativeArray) -> bool {
        Arc::ptr_eq(self.inner.storage(), other.inner.storage())
    }

    /// For NumPy, without a copy.
    #[getter]
    fn __array_interface__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let (_, typestr) =
            formats(self.inner.dtype()).ok_or_else(|| PyTypeError::new_err("opaque dtype"))?;
        let d = PyDict::new(py);
        d.set_item("version", 3)?;
        d.set_item("shape", self.shape(py)?)?;
        d.set_item("typestr", typestr)?;
        d.set_item(
            "data",
            (self.inner.as_ptr() as usize, !self.inner.is_writeable()),
        )?;
        if self.inner.is_c_contiguous() {
            d.set_item("strides", py.None())?;
        } else {
            d.set_item("strides", self.strides(py)?)?;
        }
        Ok(d)
    }

    /// # Safety
    /// Called by Python with a `Py_buffer` to fill.
    unsafe fn __getbuffer__(
        slf: Bound<'_, Self>,
        view: *mut ffi::Py_buffer,
        flags: c_int,
    ) -> PyResult<()> {
        let me = slf.borrow();
        let a = &me.inner;
        let (format, _) =
            formats(a.dtype()).ok_or_else(|| PyBufferError::new_err("opaque dtype"))?;
        if flags & ffi::PyBUF_WRITABLE != 0 && !a.is_writeable() {
            return Err(PyBufferError::new_err("the array is read-only"));
        }
        let exported = Box::new(Exported {
            shape: a.shape().iter().map(|&n| n as ffi::Py_ssize_t).collect(),
            strides: a.strides().to_vec(),
        });
        a.storage().retain_export();
        // SAFETY: Python gives a valid `view`; the pointers in it stay valid until
        // `__releasebuffer__`, which frees `internal` and ends the export.
        unsafe {
            let v = &mut *view;
            v.buf = a.as_ptr().cast::<c_void>();
            v.obj = slf.clone().into_any().into_ptr();
            v.len = (a.len() * a.dtype().size()) as ffi::Py_ssize_t;
            v.itemsize = a.dtype().size() as ffi::Py_ssize_t;
            v.readonly = c_int::from(!a.is_writeable());
            v.ndim = a.ndim() as c_int;
            v.format = if flags & ffi::PyBUF_FORMAT != 0 {
                format.as_ptr().cast_mut()
            } else {
                std::ptr::null_mut()
            };
            v.shape = exported.shape.as_ptr().cast_mut();
            v.strides = exported.strides.as_ptr().cast_mut();
            v.suboffsets = std::ptr::null_mut();
            v.internal = Box::into_raw(exported).cast();
        }
        Ok(())
    }

    /// # Safety
    /// Called by Python with a buffer that `__getbuffer__` filled.
    unsafe fn __releasebuffer__(&self, view: *mut ffi::Py_buffer) {
        // SAFETY: `internal` came from `Box::into_raw` in `__getbuffer__`.
        unsafe { drop(Box::from_raw((*view).internal.cast::<Exported>())) };
        self.inner.storage().release();
    }

    /// The same elements as a `numpy.ndarray`, without a copy: writing to one writes to both.
    fn to_numpy<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        slf.py().import("numpy")?.getattr("asarray")?.call1((slf,))
    }

    /// A copy in C (or `'F'`) order.
    #[pyo3(signature = (order = "C"))]
    fn copy(&self, order: &str) -> PyResult<Self> {
        let order = match order {
            "C" | "c" | "K" | "k" | "A" | "a" => Order::C,
            "F" | "f" => Order::F,
            _ => {
                return Err(PyValueError::new_err(
                    "order must be one of 'C', 'F', 'A', or 'K'",
                ));
            }
        };
        Ok(NativeArray {
            inner: self.inner.copy(order),
        })
    }
}

/// `a` as a `numers.native.Array` on the same memory, or `a` itself if numers does not keep
/// its dtype yet.
#[pyfunction]
pub fn _wrap<'py>(py: Python<'py>, a: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    if a.is_instance_of::<NativeArray>() {
        return Ok(a.clone());
    }
    let t = types(py);
    // SAFETY: `fields` checks that `a` is an array; its fields describe valid memory that `a`
    // keeps alive, and the storage keeps `a`.
    unsafe {
        let Some(f) = crate::array::fields(t, a.as_ptr()) else {
            return Err(PyTypeError::new_err("not a numpy.ndarray"));
        };
        let descr = &*f.descr;
        let byteorder = descr.fields.byteorder as u8;
        let Some(dtype) = from_type_num(descr.fields.type_num)
            .filter(|_| byteorder != b'>' && byteorder != b'!' || cfg!(target_endian = "big"))
        else {
            return Ok(a.clone());
        };
        let nd = f.nd as usize;
        let shape: Vec<usize> = (0..nd).map(|i| *f.dimensions.add(i) as usize).collect();
        let strides: Vec<isize> = (0..nd).map(|i| *f.strides.add(i)).collect();
        let size = dtype.size() as isize;
        // The bytes the array reaches, from its lowest to its highest.
        let (mut low, mut high) = (0isize, size);
        if !shape.contains(&0) {
            for (&n, &s) in shape.iter().zip(&strides) {
                let reach = s * (n as isize - 1);
                if reach < 0 {
                    low += reach
                } else {
                    high += reach
                }
            }
        } else {
            high = 0;
        }
        let start = f.data.cast::<u8>().offset(low);
        let Some(ptr) = NonNull::new(start) else {
            return Ok(a.clone());
        };
        let owner: Py<PyAny> = a.clone().unbind();
        let storage = Storage::foreign(ptr, (high - low) as usize, Box::new(owner));
        let writeable = f.flags & NPY_ARRAY_WRITEABLE != 0;
        match DynArray::new(
            Arc::new(storage),
            (-low) as usize,
            dtype,
            &shape,
            &strides,
            writeable,
        ) {
            Ok(inner) => Ok(Bound::new(py, NativeArray { inner })?.into_any()),
            Err(_) => Ok(a.clone()), // unaligned: NumPy keeps it
        }
    }
}
