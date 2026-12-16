//! `numers.native.Array`: an array on numers' own memory, not a `numpy.ndarray`.
//!
//! NumPy sees it through the buffer protocol and `__array_interface__`, both without a copy, and
//! `wrap` takes a NumPy array in without a copy. What is not written here in Rust,
//! `numers/native.py` does through NumPy, on views of the same memory.

use std::ffi::{CStr, c_int, c_void};
use std::ptr::NonNull;
use std::sync::Arc;

use numers::{DType, DynArray, Order, Storage};
use numpy::npyffi::{
    NPY_ARRAY_ALIGNED, NPY_ARRAY_C_CONTIGUOUS, NPY_ARRAY_F_CONTIGUOUS, NPY_ARRAY_OWNDATA,
    NPY_ARRAY_WRITEABLE, NPY_TYPES, PY_ARRAY_API, PyArrayObject, PyDataType_ALIGNMENT,
    PyDataType_ELSIZE, npy_intp,
};
use pyo3::exceptions::{PyBufferError, PyTypeError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyDict, PyList, PyTuple};

use crate::array::{Fields, fields, types};
use crate::operand::{Kind, SWAPPED};

/// The element type of a [`NativeArray`]: `numers.native.dtype`.
#[pyclass(name = "dtype", module = "numers.native", frozen, from_py_object)]
#[derive(Clone, Copy)]
pub struct PyDType(pub DType, pub c_int);

/// The second half of a [`PyDType`] when no NumPy type number is known: the usual one for its type.
const USUAL: c_int = -1;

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
            Some(d) if native => Ok(PyDType(d, num)),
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
        if self.1 == USUAL {
            return py.import("numpy")?.getattr("dtype")?.call1((self.name(),));
        }
        // SAFETY: attached; a new reference to the dtype of a builtin type number.
        unsafe {
            Bound::from_owned_ptr_or_err(py, PY_ARRAY_API.PyArray_DescrFromType(py, self.1).cast())
        }
    }

    /// The scalar type, such as `numpy.float64`.
    #[getter]
    fn r#type<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.to_numpy(py)?.getattr("type")
    }

    /// NumPy's type number.
    #[getter]
    fn num(&self, py: Python<'_>) -> PyResult<c_int> {
        self.to_numpy(py)?.getattr("num")?.extract()
    }

    /// For `numpy.dtype(x)`, which takes anything with a NumPy dtype here.
    #[getter]
    fn dtype<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.to_numpy(py)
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
        PyDType::new(py, other).is_ok_and(|o| o.0 == self.0)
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

/// The base of NumPy's views of numers' memory. It keeps the storage alive, and [`wrap`] finds
/// the storage there to share it again.
#[pyclass(module = "numers", frozen)]
pub struct Memory(pub Arc<Storage>);

/// `numers.native.Array`
#[pyclass(name = "Array", module = "numers.native")]
pub struct NativeArray {
    pub inner: DynArray,
    /// NumPy's dtype of the elements: which of `long` and `long long` it is, and all there is to
    /// know about the types that numers keeps as opaque bytes.
    descr: Py<PyAny>,
    /// NumPy's view of the same memory, made when it is first needed.
    view: PyOnceLock<Py<PyAny>>,
    /// Whether the array has its memory to itself, rather than being a view of another: NumPy's
    /// `OWNDATA`.
    owns: bool,
}

impl NativeArray {
    /// NumPy's view of the same memory, without a copy.
    pub fn view<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        // SAFETY: `descr` is a NumPy dtype that describes the elements of `inner`.
        let view = self.view.get_or_try_init(py, || unsafe {
            numpy_view(py, &self.inner, self.descr.as_ptr())
        })?;
        Ok(view.bind(py).clone())
    }

    /// Another array of the same type on `inner`.
    fn with(&self, py: Python<'_>, inner: DynArray) -> NativeArray {
        NativeArray {
            inner,
            descr: self.descr.clone_ref(py),
            view: PyOnceLock::new(),
            owns: false,
        }
    }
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

    /// numers' dtype, or NumPy's for a type numers keeps as opaque bytes.
    #[getter]
    fn dtype<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        match self.inner.dtype() {
            DType::Opaque { .. } => Ok(self.descr.bind(py).clone()),
            // SAFETY: `descr` is a NumPy dtype.
            d => {
                let num = unsafe {
                    (*self.descr.as_ptr().cast::<numpy::npyffi::PyArray_Descr>())
                        .fields
                        .type_num
                };
                Ok(Bound::new(py, PyDType(d, num))?.into_any())
            }
        }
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
    fn transposed(&self, py: Python<'_>) -> Self {
        self.with(py, self.inner.t())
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
    fn set_writeable(&mut self, py: Python<'_>, on: bool) -> PyResult<()> {
        match (on, self.inner.is_writeable()) {
            (false, _) => {
                self.inner.set_read_only();
                if let Some(view) = self.view.get(py) {
                    // SAFETY: the view is an ndarray; NumPy lets anyone clear this flag.
                    unsafe {
                        (*view.as_ptr().cast::<PyArrayObject>()).fields.flags &=
                            !NPY_ARRAY_WRITEABLE
                    };
                }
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
    fn _same_storage(&self, other: PyRef<'_, NativeArray>) -> bool {
        Arc::ptr_eq(self.inner.storage(), other.inner.storage())
    }

    /// NumPy's `OWNDATA`: the array has its memory to itself.
    #[getter]
    fn _owns(&self) -> bool {
        self.owns
    }

    /// For the tests: whether NumPy's view of this array has been made.
    #[getter]
    fn _has_view(&self) -> bool {
        self.view
            .get(unsafe { Python::assume_attached() })
            .is_some()
    }

    /// For NumPy, without a copy.
    #[getter]
    fn __array_interface__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let Some((_, typestr)) = formats(self.inner.dtype()) else {
            // NumPy describes its own types best; its view points to the same memory.
            return self.view(py)?.getattr("__array_interface__");
        };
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
        Ok(d.into_any())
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
    #[allow(clippy::wrong_self_convention)] // a Python method: PyO3 passes `&self`
    fn to_numpy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.view(py)
    }

    /// `numpy.sin(a)` and the rest: in Rust where numers has the ufunc, else NumPy on views.
    #[pyo3(signature = (ufunc, method, *inputs, **kwargs))]
    fn __array_ufunc__<'py>(
        slf: &Bound<'py, Self>,
        ufunc: &Bound<'py, PyAny>,
        method: &Bound<'py, PyAny>,
        inputs: &Bound<'py, PyTuple>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        // Rust reads numers arrays as they are; what it leaves to NumPy gets NumPy's views.
        let this = slf.as_any().clone();
        let kwargs = kwargs.map(|k| k.as_any().clone());
        let inputs = inputs.as_any().clone();
        let mut args = vec![ufunc.as_ptr(), method.as_ptr()];
        args.extend(
            inputs
                .try_iter()?
                .map(|x| x.map(|x| x.as_ptr()))
                .collect::<PyResult<Vec<_>>>()?,
        );
        let nargs = args.len();
        let names = match &kwargs {
            Some(k) => {
                let k = k.cast::<PyDict>()?;
                args.extend(k.values().iter().map(|v| v.as_ptr()));
                Some(PyTuple::new(py, k.keys())?)
            }
            None => None,
        };
        // Keeps `inputs` and `kwargs`, whose items `args` points to, alive until the call ends.
        let held = (inputs, kwargs);
        // SAFETY: `args` holds `nargs` positional arguments and one for each name, all alive.
        let result = unsafe {
            Bound::from_owned_ptr_or_err(
                py,
                crate::ufunc::array_ufunc(
                    this.as_ptr(),
                    args.as_ptr(),
                    nargs as ffi::Py_ssize_t,
                    names.as_ref().map_or(std::ptr::null_mut(), |n| n.as_ptr()),
                ),
            )?
        };
        drop(held);
        from_numpy(py, &result, &Vec::new())
    }

    /// A copy in C (or `'F'`) order.
    #[pyo3(signature = (order = "C"))]
    fn copy<'py>(&self, py: Python<'py>, order: &str) -> PyResult<Bound<'py, PyAny>> {
        let order = match order {
            "C" | "c" | "K" | "k" | "A" | "a" => Order::C,
            "F" | "f" => Order::F,
            _ => {
                return Err(PyValueError::new_err(
                    "order must be one of 'C', 'F', 'A', or 'K'",
                ));
            }
        };
        if let DType::Opaque { .. } = self.inner.dtype() {
            // Opaque bytes may be objects, which a plain copy does not count references to.
            let copy = self
                .view(py)?
                .call_method1("copy", (if order == Order::F { "F" } else { "C" },))?;
            return wrap(py, &copy);
        }
        let mut copy = self.with(py, self.inner.copy(order));
        copy.owns = true;
        Ok(Bound::new(py, copy)?.into_any())
    }
}

/// A `numpy.ndarray` over the elements of `a`, with a [`Memory`] for its base.
///
/// # Safety
/// `descr` is a NumPy dtype that describes the elements of `a`.
unsafe fn numpy_view(
    py: Python<'_>,
    a: &DynArray,
    descr: *mut ffi::PyObject,
) -> PyResult<Py<PyAny>> {
    unsafe {
        let t = types(py);
        let shape: Vec<npy_intp> = a.shape().iter().map(|&n| n as npy_intp).collect();
        let mut strides: Vec<npy_intp> = a.strides().to_vec();
        let flags = if a.is_writeable() {
            NPY_ARRAY_WRITEABLE
        } else {
            0
        };
        ffi::Py_INCREF(descr); // stolen
        let view = PY_ARRAY_API.PyArray_NewFromDescr(
            py,
            t.ndarray,
            descr.cast(),
            a.ndim() as c_int,
            shape.as_ptr().cast_mut(),
            strides.as_mut_ptr(),
            a.as_ptr().cast(),
            flags,
            std::ptr::null_mut(),
        );
        let view = Bound::from_owned_ptr_or_err(py, view)?;
        let memory = Bound::new(py, Memory(a.storage().clone()))?;
        // It takes the reference to `memory`.
        if PY_ARRAY_API.PyArray_SetBaseObject(py, view.as_ptr().cast(), memory.into_ptr()) < 0 {
            return Err(PyErr::fetch(py));
        }
        Ok(view.unbind())
    }
}

/// A new numers array of NumPy's type `type_num`, or `None` for the types numers does not keep.
/// Null with an error set if NumPy does not know the type.
///
/// # Safety
/// Attached to Python.
pub unsafe fn new_memory_array(
    py: Python<'_>,
    type_num: c_int,
    shape: &[usize],
    fortran: bool,
) -> Option<*mut ffi::PyObject> {
    let dtype = from_type_num(type_num)?;
    if shape.contains(&0) {
        return None; // no memory to own, and NumPy has strides of its own for it
    }
    let order = if fortran { Order::F } else { Order::C };
    let inner = DynArray::zeros(dtype, shape, order).ok()?; // NumPy reports what is wrong
    // SAFETY: attached; a new reference.
    let descr = unsafe {
        Bound::from_owned_ptr_or_err(py, PY_ARRAY_API.PyArray_DescrFromType(py, type_num).cast())
    };
    let new = descr.and_then(|descr| {
        let a = NativeArray {
            inner,
            descr: descr.unbind(),
            view: PyOnceLock::new(),
            owns: true,
        };
        Bound::new(py, a)
    });
    Some(new.map_or_else(
        |e| {
            e.restore(py);
            std::ptr::null_mut()
        },
        |a| a.into_any().into_ptr(),
    ))
}

/// [`fields`] of a numers array.
///
/// # Safety
/// Attached to Python; `obj` is a [`NativeArray`].
pub unsafe fn fields_of(obj: *mut ffi::PyObject) -> Option<Fields> {
    unsafe {
        let py = Python::assume_attached();
        let a = Borrowed::from_ptr(py, obj)
            .cast_unchecked::<NativeArray>()
            .try_borrow()
            .ok()?;
        let i = &a.inner;
        let align = i.dtype().align() as isize;
        let aligned = (i.as_ptr() as isize) % align == 0
            && i.shape()
                .iter()
                .zip(i.strides())
                .all(|(&n, &s)| n <= 1 || s % align == 0);
        let flags = [
            (i.is_c_contiguous(), NPY_ARRAY_C_CONTIGUOUS),
            (i.is_f_contiguous(), NPY_ARRAY_F_CONTIGUOUS),
            (a.owns, NPY_ARRAY_OWNDATA),
            (aligned, NPY_ARRAY_ALIGNED),
            (i.is_writeable(), NPY_ARRAY_WRITEABLE),
        ]
        .iter()
        .filter(|f| f.0)
        .fold(0, |all, f| all | f.1);
        // The shape and strides live in `inner`, inside the object, as long as it does.
        Some(Fields {
            data: i.as_ptr().cast(),
            nd: i.ndim() as c_int,
            dimensions: i.shape().as_ptr() as *mut npy_intp,
            strides: i.strides().as_ptr() as *mut npy_intp,
            base: std::ptr::null_mut(),
            descr: a.descr.as_ptr().cast(),
            flags,
        })
    }
}

/// NumPy's `PyArray_CopyInto`, for numers arrays too: 0 if it worked, -1 with an error set.
///
/// # Safety
/// Attached to Python; both are alive arrays.
pub unsafe fn copy_into(py: Python<'_>, dst: *mut ffi::PyObject, src: *mut ffi::PyObject) -> c_int {
    unsafe {
        let (dst, src) = (numpy_of(py, dst), numpy_of(py, src));
        if dst.is_null() || src.is_null() {
            return -1;
        }
        PY_ARRAY_API.PyArray_CopyInto(py, dst.cast(), src.cast())
    }
}

/// NumPy's `PyArray_Return`, for numers arrays too: a 0-d array becomes a NumPy scalar. Steals
/// `obj`.
///
/// # Safety
/// Attached to Python; `obj` is an alive array.
pub unsafe fn array_return(py: Python<'_>, obj: *mut ffi::PyObject) -> *mut ffi::PyObject {
    unsafe {
        let view = numpy_of(py, obj);
        if view != obj && !view.is_null() {
            ffi::Py_INCREF(view);
            ffi::Py_DECREF(obj);
        } else if view.is_null() {
            ffi::Py_DECREF(obj);
            return view;
        }
        PY_ARRAY_API.PyArray_Return(py, view.cast())
    }
}

/// `obj` for NumPy's C functions: a numers array's view of its memory, anything else itself.
/// Borrowed, like `obj`; null with an error set if the view cannot be made.
///
/// # Safety
/// Attached to Python; `obj` is alive.
pub unsafe fn numpy_of(py: Python<'_>, obj: *mut ffi::PyObject) -> *mut ffi::PyObject {
    unsafe {
        let Ok(a) = Borrowed::from_ptr(py, obj).cast::<NativeArray>() else {
            return obj;
        };
        // The array keeps its view, so the pointer outlives the reference dropped here.
        match a.borrow().view(py) {
            Ok(v) => v.as_ptr(),
            Err(e) => {
                e.restore(py);
                std::ptr::null_mut()
            }
        }
    }
}

/// `a`, a `numpy.ndarray`, as a numers array on the same memory. A view of numers' memory shares
/// its storage again; any other array is kept alive for as long as the memory is used.
pub fn wrap<'py>(py: Python<'py>, a: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    if a.is_instance_of::<NativeArray>() {
        return Ok(a.clone());
    }
    let t = types(py);
    // SAFETY: `fields` checks that `a` is an array; its fields describe valid memory that `a`
    // keeps alive, and the storage keeps `a`, or the `Memory` at the end of its bases.
    unsafe {
        let Some(f) = fields(t, a.as_ptr()) else {
            return Err(PyTypeError::new_err("not a numpy.ndarray"));
        };
        let descr = f.descr;
        let nd = f.nd as usize;
        let shape: Vec<usize> = (0..nd).map(|i| *f.dimensions.add(i) as usize).collect();
        let strides: Vec<isize> = (0..nd).map(|i| *f.strides.add(i)).collect();
        let writeable = f.flags & NPY_ARRAY_WRITEABLE != 0;
        let size = PyDataType_ELSIZE(py, descr) as usize;
        let opaque = DType::opaque(size, PyDataType_ALIGNMENT(py, descr).max(1) as usize);
        let known = from_type_num((*descr).fields.type_num)
            .filter(|_| (*descr).fields.byteorder as u8 != SWAPPED);
        // An array of NumPy's on numers' memory: the `Memory` at the end of its bases.
        let mut base = f.base;
        let mut ours = None;
        while !base.is_null() {
            if let Ok(m) = Borrowed::from_ptr(py, base).cast::<Memory>() {
                ours = Some(m.get().0.clone());
                break;
            }
            if let Ok(n) = Borrowed::from_ptr(py, base).cast::<NativeArray>() {
                ours = Some(n.borrow().inner.storage().clone());
                break;
            }
            base = match fields(t, base) {
                Some(b) => b.base,
                None => break,
            };
        }
        let data = f.data.cast::<u8>();
        let place = |dtype: DType| -> Option<DynArray> {
            if let Some(storage) = &ours {
                let offset = (data as usize).checked_sub(storage.as_ptr() as usize)?;
                if let Ok(a) =
                    DynArray::new(storage.clone(), offset, dtype, &shape, &strides, writeable)
                {
                    return Some(a);
                }
            }
            // The bytes the array reaches, from its lowest to its highest.
            let (mut low, mut high) = (0isize, dtype.size() as isize);
            if shape.contains(&0) {
                high = 0;
            } else {
                for (&n, &s) in shape.iter().zip(&strides) {
                    let reach = s * (n as isize - 1);
                    if reach < 0 {
                        low += reach
                    } else {
                        high += reach
                    }
                }
            }
            let start = NonNull::new(data.offset(low))?;
            let owner: Py<PyAny> = a.clone().unbind();
            let storage = Storage::foreign(start, (high - low) as usize, Box::new(owner));
            DynArray::new(
                Arc::new(storage),
                (-low) as usize,
                dtype,
                &shape,
                &strides,
                writeable,
            )
            .ok()
        };
        // Unaligned elements are opaque bytes to Rust, which leaves them to NumPy.
        let inner = known
            .and_then(&place)
            .or_else(|| opaque.as_ref().ok().and_then(|&d| place(d)))
            .or_else(|| DType::opaque(size, 1).ok().and_then(&place));
        let Some(inner) = inner else {
            return Ok(a.clone()); // no bytes to keep, such as `str` of length 0
        };
        let view = PyOnceLock::new();
        if ffi::Py_TYPE(a.as_ptr()) == t.ndarray {
            let _ = view.set(py, a.clone().unbind());
        }
        // A new array on numers' memory has its `Memory` for base and starts where the memory does.
        let owns = match &ours {
            Some(storage) => {
                Borrowed::from_ptr(py, f.base).cast::<Memory>().is_ok()
                    && inner.as_ptr() == storage.as_ptr()
                    && inner.len() * inner.dtype().size() == storage.len()
            }
            None => f.flags & NPY_ARRAY_OWNDATA != 0,
        };
        let descr = Bound::from_borrowed_ptr(py, descr.cast()).unbind();
        Ok(Bound::new(
            py,
            NativeArray {
                inner,
                descr,
                view,
                owns,
            },
        )?
        .into_any())
    }
}

/// `a` as a numers array on the same memory, or `a` itself if it is not a NumPy array.
#[pyfunction]
pub fn _wrap<'py>(py: Python<'py>, a: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    wrap(py, a)
}

/// `x` with numers arrays as NumPy's views of them, in tuples, lists and dicts too.
#[pyfunction]
pub fn _to_numpy<'py>(py: Python<'py>, x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    to_numpy(py, x, &mut Vec::new())
}

/// `x` with NumPy's arrays as numers arrays on the same memory, in tuples and lists too.
#[pyfunction]
pub fn _from_numpy<'py>(py: Python<'py>, x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    from_numpy(py, x, &Vec::new())
}

/// The arrays that stood in for numers arrays in a call to NumPy, and which they stood for.
pub type Seen = Vec<(*mut ffi::PyObject, Py<PyAny>)>;

/// `x` with numers arrays and dtypes as NumPy's, in tuples, lists and dicts too. Each view is
/// remembered in `seen`, so that [`from_numpy`] gives the very array it stood for.
pub fn to_numpy<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    seen: &mut Seen,
) -> PyResult<Bound<'py, PyAny>> {
    if let Ok(a) = x.cast::<NativeArray>() {
        let view = a.borrow().view(py)?;
        seen.push((view.as_ptr(), x.clone().unbind()));
        return Ok(view);
    }
    if let Ok(d) = x.cast::<PyDType>() {
        return d.get().to_numpy(py);
    }
    // ponytail: walks every item of nested lists, such as the rows given to `array`; mark the
    // containers that hold no numers array if that shows in profiles.
    if x.is_exact_instance_of::<PyTuple>() || x.is_exact_instance_of::<PyList>() {
        let items: Vec<_> = x.try_iter()?.collect::<PyResult<_>>()?;
        let mut changed = false;
        let mut new = Vec::with_capacity(items.len());
        for item in &items {
            let n = to_numpy(py, item, seen)?;
            changed |= !n.is(item);
            new.push(n);
        }
        if !changed {
            return Ok(x.clone());
        }
        return if x.is_exact_instance_of::<PyTuple>() {
            Ok(PyTuple::new(py, new)?.into_any())
        } else {
            Ok(PyList::new(py, new)?.into_any())
        };
    }
    if let Ok(d) = x.cast_exact::<PyDict>() {
        let new = PyDict::new(py);
        for (k, v) in d.iter() {
            new.set_item(k, to_numpy(py, &v, seen)?)?;
        }
        return Ok(new.into_any());
    }
    Ok(x.clone())
}

/// `x` with NumPy's arrays as numers arrays, in tuples, lists and named tuples too.
pub fn from_numpy<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    seen: &Seen,
) -> PyResult<Bound<'py, PyAny>> {
    let t = types(py);
    // SAFETY: a type check of a valid object.
    if unsafe { fields(t, x.as_ptr()) }.is_some() {
        if let Some((_, ours)) = seen.iter().find(|(view, _)| *view == x.as_ptr()) {
            return Ok(ours.bind(py).clone());
        }
        return wrap(py, x);
    }
    if let Ok(tuple) = x.cast::<PyTuple>() {
        let items = tuple
            .iter()
            .map(|item| from_numpy(py, &item, seen))
            .collect::<PyResult<Vec<_>>>()?;
        if x.is_exact_instance_of::<PyTuple>() {
            return Ok(PyTuple::new(py, items)?.into_any());
        }
        if x.hasattr("_fields")? {
            return x.get_type().call1(PyTuple::new(py, items)?);
        }
        return Ok(x.clone());
    }
    if let Ok(list) = x.cast_exact::<PyList>() {
        let items = list
            .iter()
            .map(|item| from_numpy(py, &item, seen))
            .collect::<PyResult<Vec<_>>>()?;
        return Ok(PyList::new(py, items)?.into_any());
    }
    Ok(x.clone())
}
