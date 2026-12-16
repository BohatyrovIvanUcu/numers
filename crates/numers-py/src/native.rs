//! `numers.native.Array`: an array on numers' own memory, not a `numpy.ndarray`.
//!
//! NumPy sees it through the buffer protocol and `__array_interface__`, both without a copy, and
//! `wrap` takes a NumPy array in without a copy. What is not written here in Rust,
//! `numers/native.py` does through NumPy, on views of the same memory.

use std::ffi::{CStr, c_int, c_void};
use std::ptr::NonNull;
use std::sync::Arc;

use numers::manip_dyn::{self, Layout};
use numers::ufunc::Arg;
use numers::{
    Casting, Complex, DType, DynArray, FloatMode, Order, PrintOptions, Sign, Storage, complex_dyn,
    shape_dyn,
};
use numpy::npyffi::{
    NPY_ARRAY_ALIGNED, NPY_ARRAY_C_CONTIGUOUS, NPY_ARRAY_F_CONTIGUOUS, NPY_ARRAY_OWNDATA,
    NPY_ARRAY_WRITEABLE, NPY_TYPES, PY_ARRAY_API, PyArrayObject, PyDataType_ALIGNMENT,
    PyDataType_ELSIZE, npy_intp,
};
use pyo3::exceptions::{PyBufferError, PyIndexError, PyTypeError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyBool, PyBytes, PyComplex, PyDict, PyFloat, PyInt, PyList, PySlice, PyTuple};

use crate::array::{Fields, fields, types};
use crate::operand::Kind;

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
    /// The numers array whose memory this one views, if known: NumPy's `base`.
    base: Option<Py<PyAny>>,
}

impl NativeArray {
    /// `a[key]` for keys of Python ints, slices, `...` and `None`: `(inner_view, is_scalar_index)`.
    /// `None` for other keys, and for indexes out of range, which NumPy reports.
    fn basic_view(
        a: &DynArray,
        py: Python<'_>,
        key: &Bound<'_, PyAny>,
    ) -> PyResult<Option<(DynArray, bool)>> {
        let items: Vec<Bound<'_, PyAny>> = match key.cast_exact::<PyTuple>() {
            Ok(tuple) => tuple.iter().collect(),
            Err(_) => vec![key.clone()],
        };
        let int = |x: &Bound<'_, PyAny>| x.is_exact_instance_of::<PyInt>();
        let slice = |x: &Bound<'_, PyAny>| x.is_exact_instance_of::<PySlice>();
        let ellipsis = |x: &Bound<'_, PyAny>| x.is(py.Ellipsis());
        if !items
            .iter()
            .all(|x| int(x) || slice(x) || ellipsis(x) || x.is_none())
        {
            return Ok(None);
        }
        let used = items.iter().filter(|x| int(x) || slice(x)).count();
        if used > a.ndim() || items.iter().filter(|x| ellipsis(x)).count() > 1 {
            return Ok(None);
        }
        let (mut shape, mut strides, mut delta, mut axis) = (Vec::new(), Vec::new(), 0isize, 0);
        for x in &items {
            if x.is_none() {
                shape.push(1);
                strides.push(0);
            } else if ellipsis(x) {
                for _ in 0..a.ndim() - used {
                    shape.push(a.shape()[axis]);
                    strides.push(a.strides()[axis]);
                    axis += 1;
                }
            } else {
                let (n, s) = (a.shape()[axis] as isize, a.strides()[axis]);
                if int(x) {
                    let Ok(i) = x.extract::<isize>() else {
                        return Ok(None);
                    };
                    let i = if i < 0 { i + n } else { i };
                    if !(0..n).contains(&i) {
                        return Ok(None);
                    }
                    delta += i * s;
                } else {
                    let r = x.cast::<PySlice>()?.indices(n)?;
                    if r.slicelength > 0 {
                        delta += r.start * s;
                    }
                    shape.push(r.slicelength);
                    strides.push(s * r.step);
                }
                axis += 1;
            }
        }
        shape.extend_from_slice(&a.shape()[axis..]);
        strides.extend_from_slice(&a.strides()[axis..]);
        let Ok(inner) = a.view(delta, &shape, &strides) else {
            return Ok(None); // more axes than numers keeps
        };
        let scalar = shape.is_empty() && !items.iter().any(ellipsis);
        Ok(Some((inner, scalar)))
    }

    /// `a[key]` for keys of Python ints, slices, `...` and `None`: a view of the same memory, or
    /// a NumPy scalar for a single element. `None` for other keys, and for indexes out of range,
    /// which NumPy reports.
    fn basic<'py>(
        slf: &Bound<'py, Self>,
        key: &Bound<'py, PyAny>,
    ) -> PyResult<Option<Bound<'py, PyAny>>> {
        let (py, me) = (slf.py(), slf.borrow());
        let Some((inner, scalar)) = Self::basic_view(&me.inner, py, key)? else {
            return Ok(None);
        };
        if scalar {
            if let DType::Opaque { .. } = inner.dtype() {
                return Ok(None);
            }
            // SAFETY: `descr` is a NumPy dtype; the element lives in the storage that `inner` holds.
            return unsafe {
                let num = (*me.descr.as_ptr().cast::<numpy::npyffi::PyArray_Descr>())
                    .fields
                    .type_num;
                Bound::from_owned_ptr_or_err(py, crate::ufunc::new_scalar(py, num, inner.as_ptr()))
            }
            .map(Some);
        }
        drop(me);
        Ok(Some(Bound::new(py, Self::view_of(slf, inner))?.into_any()))
    }

    /// NumPy's view of the same memory, without a copy.
    pub fn view<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        // SAFETY: `descr` is a NumPy dtype that describes the elements of `inner`.
        let view = self.view.get_or_try_init(py, || unsafe {
            numpy_view(py, &self.inner, self.descr.as_ptr())
        })?;
        Ok(view.bind(py).clone())
    }

    /// NumPy's type number of the elements: which of `long` and `long long` they are.
    pub fn type_num(&self) -> c_int {
        // SAFETY: `descr` is a NumPy dtype, alive as long as `self`.
        unsafe {
            (*self.descr.as_ptr().cast::<numpy::npyffi::PyArray_Descr>())
                .fields
                .type_num
        }
    }

    /// A numers array on `inner`, whose elements are NumPy's type `num`; `owns` if nothing else
    /// sees its storage.
    pub fn from_dyn(py: Python<'_>, inner: DynArray, num: c_int) -> PyResult<Bound<'_, PyAny>> {
        // SAFETY: attached; a new reference to the dtype of a builtin type number.
        let descr = unsafe {
            Bound::from_owned_ptr_or_err(py, PY_ARRAY_API.PyArray_DescrFromType(py, num).cast())?
        };
        let owns = Arc::strong_count(inner.storage()) == 1;
        let a = NativeArray {
            inner,
            descr: descr.unbind(),
            view: PyOnceLock::new(),
            owns,
            base: None,
        };
        Ok(Bound::new(py, a)?.into_any())
    }

    /// Another array of the same type on `inner`.
    fn with(&self, py: Python<'_>, inner: DynArray) -> NativeArray {
        NativeArray {
            inner,
            descr: self.descr.clone_ref(py),
            view: PyOnceLock::new(),
            owns: false,
            base: None,
        }
    }

    /// A view of `slf`'s memory: its base is `slf`, or what `slf` itself views, like NumPy's.
    pub(crate) fn view_of(slf: &Bound<'_, Self>, inner: DynArray) -> NativeArray {
        let py = slf.py();
        let me = slf.borrow();
        let mut view = me.with(py, inner);
        view.base = Some(base_of(slf.as_any()));
        view
    }

    /// A view of `slf`'s memory with another built-in NumPy type `num`.
    pub(crate) fn view_as(slf: &Bound<'_, Self>, inner: DynArray, num: c_int) -> PyResult<Self> {
        let py = slf.py();
        // SAFETY: attached; a new reference to the dtype of a builtin type number.
        let descr = unsafe {
            Bound::from_owned_ptr_or_err(py, PY_ARRAY_API.PyArray_DescrFromType(py, num).cast())?
        };
        Ok(NativeArray {
            inner,
            descr: descr.unbind(),
            view: PyOnceLock::new(),
            owns: false,
            base: Some(base_of(slf.as_any())),
        })
    }
}

/// Converts the single element of `dtype` at `ptr` to its native Python value (`bool`, `int`,
/// `float`, `complex`).
///
/// # Safety
/// `ptr` points to a valid, aligned element of non-opaque `dtype`.
unsafe fn scalar_to_py(py: Python<'_>, dtype: DType, ptr: *const u8) -> PyResult<Bound<'_, PyAny>> {
    unsafe {
        Ok(match dtype {
            DType::Bool => PyBool::new(py, *ptr != 0).to_owned().into_any(),
            DType::I8 => (*ptr.cast::<i8>()).into_pyobject(py)?.into_any(),
            DType::U8 => (*ptr).into_pyobject(py)?.into_any(),
            DType::I16 => ptr.cast::<i16>().read().into_pyobject(py)?.into_any(),
            DType::U16 => ptr.cast::<u16>().read().into_pyobject(py)?.into_any(),
            DType::I32 => ptr.cast::<i32>().read().into_pyobject(py)?.into_any(),
            DType::U32 => ptr.cast::<u32>().read().into_pyobject(py)?.into_any(),
            DType::I64 => ptr.cast::<i64>().read().into_pyobject(py)?.into_any(),
            DType::U64 => ptr.cast::<u64>().read().into_pyobject(py)?.into_any(),
            DType::F32 => (ptr.cast::<f32>().read() as f64)
                .into_pyobject(py)?
                .into_any(),
            DType::F64 => ptr.cast::<f64>().read().into_pyobject(py)?.into_any(),
            DType::C64 => {
                let c = ptr.cast::<Complex<f32>>().read();
                PyComplex::from_doubles(py, c.re as f64, c.im as f64).into_any()
            }
            DType::C128 => {
                let c = ptr.cast::<Complex<f64>>().read();
                PyComplex::from_doubles(py, c.re, c.im).into_any()
            }
            DType::Opaque { .. } => return Err(PyTypeError::new_err("opaque dtype")),
        })
    }
}

fn to_list_rec<'py>(
    py: Python<'py>,
    a: &DynArray,
    axis: usize,
    offset: isize,
) -> PyResult<Bound<'py, PyAny>> {
    if axis == a.ndim() {
        // SAFETY: `DynArray::new` checked every element offset lies in bounds and is aligned.
        return unsafe { scalar_to_py(py, a.dtype(), a.as_ptr().offset(offset)) };
    }
    let n = a.shape()[axis];
    let s = a.strides()[axis];
    let mut items = Vec::with_capacity(n);
    for i in 0..n {
        items.push(to_list_rec(py, a, axis + 1, offset + i as isize * s)?);
    }
    Ok(PyList::new(py, items)?.into_any())
}

fn print_options(py: Python<'_>) -> PyResult<Option<PrintOptions>> {
    let d = py.import("numpy")?.getattr("get_printoptions")?.call0()?;
    let d = d.cast::<PyDict>()?;
    if d.get_item("legacy")?
        .is_some_and(|v| v.is_truthy().unwrap_or(true))
        || d.get_item("formatter")?.is_some_and(|v| !v.is_none())
    {
        return Ok(None);
    }
    let get = |k: &str| {
        d.get_item(k)?
            .ok_or_else(|| PyValueError::new_err(k.to_string()))
    };
    let sign = match get("sign")?.extract::<String>()?.as_str() {
        "-" => Sign::Minus,
        "+" => Sign::Plus,
        " " => Sign::Space,
        _ => return Ok(None),
    };
    let floatmode = match get("floatmode")?.extract::<String>()?.as_str() {
        "fixed" => FloatMode::Fixed,
        "unique" => FloatMode::Unique,
        "maxprec" => FloatMode::MaxPrec,
        "maxprec_equal" => FloatMode::MaxPrecEqual,
        _ => return Ok(None),
    };
    Ok(Some(PrintOptions {
        precision: get("precision")?.extract()?,
        threshold: get("threshold")?.extract()?,
        edgeitems: get("edgeitems")?.extract()?,
        linewidth: get("linewidth")?.extract()?,
        suppress: get("suppress")?.extract()?,
        nanstr: get("nanstr")?.extract()?,
        infstr: get("infstr")?.extract()?,
        sign,
        floatmode,
        legacy: false,
    }))
}

/// Assigns Python `value` into `target` in Rust when possible without touching NumPy; returns
/// `false` for cases left to NumPy (warnings, overflows, lists, opaque dtypes).
fn assign_dyn(py: Python<'_>, target: &DynArray, value: &Bound<'_, PyAny>) -> bool {
    let dt = target.dtype();
    if !target.is_writeable() || matches!(dt, DType::Opaque { .. }) {
        return false;
    }
    if value.is_exact_instance_of::<PyBool>() {
        let v = i64::from(value.is_truthy().unwrap_or(false));
        return manip_dyn::copyto(target, Arg::Int(v), Casting::Unsafe, None).is_ok();
    }
    if value.is_exact_instance_of::<PyInt>() {
        let Ok(v) = value.extract::<i64>() else {
            return false;
        };
        return manip_dyn::copyto(target, Arg::Int(v), Casting::Unsafe, None).is_ok();
    }
    if value.is_exact_instance_of::<PyFloat>() {
        let v = unsafe { ffi::PyFloat_AsDouble(value.as_ptr()) };
        return manip_dyn::copyto(target, Arg::Float(v), Casting::Unsafe, None).is_ok();
    }
    if let Ok(c) = value.cast_exact::<PyComplex>() {
        if !matches!(dt, DType::C64 | DType::C128) {
            return false;
        }
        let Ok(arr) = DynArray::from_vec(vec![Complex::new(c.real(), c.imag())], &[]) else {
            return false;
        };
        return manip_dyn::copyto(target, Arg::Array(&arr), Casting::Unsafe, None).is_ok();
    }
    let _ = py;
    let Some(src) = crate::bridge::dyn_array(value) else {
        return false;
    };
    manip_dyn::copyto(target, Arg::Array(&src), Casting::Unsafe, None).is_ok()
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
    fn transposed(slf: &Bound<'_, Self>) -> Self {
        let inner = slf.borrow().inner.t();
        Self::view_of(slf, inner)
    }

    #[getter(mT)]
    fn matrix_transpose(slf: &Bound<'_, Self>) -> PyResult<Self> {
        let inner = shape_dyn::matrix_transpose(&slf.borrow().inner)
            .map_err(|_| PyValueError::new_err("matrix transpose with ndim < 2 is undefined"))?;
        Ok(Self::view_of(slf, inner))
    }

    #[getter]
    fn real<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        let inner = slf.borrow().inner.clone();
        if matches!(inner.dtype(), DType::Opaque { .. }) {
            let v = slf.borrow().view(py)?.getattr("real")?;
            return from_numpy(py, &v, &Vec::new());
        }
        let Some(real_dt) = complex_dyn::real_dtype(inner.dtype()) else {
            return Ok(slf.clone().into_any());
        };
        let part = complex_dyn::real(&inner).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let num = crate::bridge::type_num(real_dt).expect("real dtype has type number");
        Ok(Bound::new(py, Self::view_as(slf, part, num)?)?.into_any())
    }

    #[setter]
    fn set_real(slf: &Bound<'_, Self>, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let py = slf.py();
        let inner = slf.borrow().inner.clone();
        if !matches!(inner.dtype(), DType::Opaque { .. }) && inner.is_writeable() {
            let target = match complex_dyn::real(&inner) {
                Ok(t) => t,
                Err(e) => return Err(PyValueError::new_err(e.to_string())),
            };
            if assign_dyn(py, &target, value) {
                return Ok(());
            }
        }
        let mut seen = Vec::new();
        let val = to_numpy(py, value, &mut seen)?;
        slf.borrow().view(py)?.setattr("real", val)
    }

    #[getter]
    fn imag<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        let (inner, type_num) = {
            let me = slf.borrow();
            (me.inner.clone(), me.type_num())
        };
        if matches!(inner.dtype(), DType::Opaque { .. }) {
            let v = slf.borrow().view(py)?.getattr("imag")?;
            return from_numpy(py, &v, &Vec::new());
        }
        let part = complex_dyn::imag(&inner).map_err(|e| PyValueError::new_err(e.to_string()))?;
        if let Some(real_dt) = complex_dyn::real_dtype(inner.dtype()) {
            let num = crate::bridge::type_num(real_dt).expect("real dtype has type number");
            return Ok(Bound::new(py, Self::view_as(slf, part, num)?)?.into_any());
        }
        NativeArray::from_dyn(py, part, type_num)
    }

    #[setter]
    fn set_imag(slf: &Bound<'_, Self>, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let py = slf.py();
        let inner = slf.borrow().inner.clone();
        if !matches!(inner.dtype(), DType::Opaque { .. }) {
            if complex_dyn::real_dtype(inner.dtype()).is_none() {
                return Err(PyTypeError::new_err(
                    "Cannot set imaginary part of non-complex array.",
                ));
            }
            if inner.is_writeable()
                && let Ok(target) = complex_dyn::imag(&inner)
                && assign_dyn(py, &target, value)
            {
                return Ok(());
            }
        }
        let mut seen = Vec::new();
        let val = to_numpy(py, value, &mut seen)?;
        slf.borrow().view(py)?.setattr("imag", val)
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        if !matches!(self.inner.dtype(), DType::Opaque { .. })
            && crate::bridge::type_num(self.inner.dtype()) == Some(self.type_num())
            && let Some(opts) = print_options(py)?
        {
            return Ok(numers::array_repr(&self.inner, &opts));
        }
        Ok(self.view(py)?.repr()?.to_string())
    }

    fn __str__(&self, py: Python<'_>) -> PyResult<String> {
        if !matches!(self.inner.dtype(), DType::Opaque { .. })
            && let Some(opts) = print_options(py)?
        {
            return Ok(numers::array_str(&self.inner, &opts));
        }
        Ok(self.view(py)?.str()?.to_string())
    }

    fn tolist<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        if matches!(self.inner.dtype(), DType::Opaque { .. }) {
            return self.view(py)?.call_method0("tolist");
        }
        to_list_rec(py, &self.inner, 0, 0)
    }

    #[pyo3(signature = (*args))]
    fn item<'py>(
        &self,
        py: Python<'py>,
        args: &Bound<'py, PyTuple>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let a = &self.inner;
        if matches!(a.dtype(), DType::Opaque { .. }) {
            return self.view(py)?.call_method("item", args, None);
        }
        let ptr = match args.len() {
            0 => {
                if a.len() != 1 {
                    return Err(PyValueError::new_err(
                        "can only convert an array of size 1 to a Python scalar",
                    ));
                }
                a.as_ptr()
            }
            1 => {
                let first = args.get_item(0)?;
                if let Ok(tup) = first.cast::<PyTuple>() {
                    return self.item(py, tup);
                }
                let Ok(mut idx) = first.extract::<isize>() else {
                    return self.view(py)?.call_method("item", args, None);
                };
                let len = a.len() as isize;
                if idx < 0 {
                    idx += len;
                }
                if !(0..len).contains(&idx) {
                    return Err(PyIndexError::new_err(format!(
                        "index {idx} is out of bounds for size {len}"
                    )));
                }
                let mut rem = idx as usize;
                let mut off = 0isize;
                for (&dim, &st) in a.shape().iter().zip(a.strides()).rev() {
                    let coord = rem % dim;
                    rem /= dim;
                    off += coord as isize * st;
                }
                // SAFETY: `off` sums valid coordinate strides within `a`.
                unsafe { a.as_ptr().offset(off) }
            }
            n if n == a.ndim() => {
                let mut off = 0isize;
                for (axis, item) in args.iter().enumerate() {
                    let Ok(mut idx) = item.extract::<isize>() else {
                        return self.view(py)?.call_method("item", args, None);
                    };
                    let dim = a.shape()[axis] as isize;
                    if idx < 0 {
                        idx += dim;
                    }
                    if !(0..dim).contains(&idx) {
                        return Err(PyIndexError::new_err(format!(
                            "index {idx} is out of bounds for axis {axis} with size {dim}"
                        )));
                    }
                    off += idx * a.strides()[axis];
                }
                // SAFETY: `off` sums valid coordinate strides within `a`.
                unsafe { a.as_ptr().offset(off) }
            }
            _ => return self.view(py)?.call_method("item", args, None),
        };
        // SAFETY: `ptr` points to a valid element inside `a`.
        unsafe { scalar_to_py(py, a.dtype(), ptr) }
    }

    #[pyo3(signature = (order = "C"))]
    fn tobytes<'py>(&self, py: Python<'py>, order: &str) -> PyResult<Bound<'py, PyAny>> {
        let layout = match order {
            "C" | "c" => Layout::C,
            "F" | "f" => Layout::F,
            "A" | "a" => Layout::A,
            "K" | "k" => Layout::K,
            _ => {
                return Err(PyValueError::new_err(
                    "order must be one of 'C', 'F', 'A', or 'K'",
                ));
            }
        };
        let a = &self.inner;
        if matches!(a.dtype(), DType::Opaque { .. }) {
            return self.view(py)?.call_method1("tobytes", (order,));
        }
        if a.is_empty() {
            return Ok(PyBytes::new(py, &[]).into_any());
        }
        let nbytes = a.len() * a.dtype().size();
        let already = match layout {
            Layout::C => a.is_c_contiguous(),
            Layout::F => a.is_f_contiguous(),
            Layout::A | Layout::K => a.is_c_contiguous() || a.is_f_contiguous(),
        };
        if already {
            // SAFETY: contiguous layout covers `nbytes` starting at `a.as_ptr()`.
            let slice = unsafe { std::slice::from_raw_parts(a.as_ptr(), nbytes) };
            return Ok(PyBytes::new(py, slice).into_any());
        }
        let copy = manip_dyn::copy(a, layout).map_err(|e| PyValueError::new_err(e.to_string()))?;
        // SAFETY: `manip_dyn::copy` allocates exact storage of `nbytes` in `layout` order.
        let slice = unsafe { std::slice::from_raw_parts(copy.as_ptr(), nbytes) };
        Ok(PyBytes::new(py, slice).into_any())
    }

    /// The numers array whose memory this one views, or `None`.
    #[getter]
    fn base(&self, py: Python<'_>) -> Option<Py<PyAny>> {
        self.base.as_ref().map(|b| b.clone_ref(py))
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

    // The operators: `crate::ops`, which computes in Rust where it can and asks NumPy otherwise.

    fn __add__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        // SAFETY: attached, with two alive objects.
        unsafe {
            owned(
                slf.py(),
                crate::ops::Py_nb_add(slf.as_ptr(), other.as_ptr()),
            )
        }
    }

    fn __radd__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        // SAFETY: as above.
        unsafe {
            owned(
                slf.py(),
                crate::ops::Py_nb_add(other.as_ptr(), slf.as_ptr()),
            )
        }
    }

    fn __sub__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        // SAFETY: attached, with two alive objects.
        unsafe {
            owned(
                slf.py(),
                crate::ops::Py_nb_subtract(slf.as_ptr(), other.as_ptr()),
            )
        }
    }

    fn __rsub__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        // SAFETY: as above.
        unsafe {
            owned(
                slf.py(),
                crate::ops::Py_nb_subtract(other.as_ptr(), slf.as_ptr()),
            )
        }
    }

    fn __mul__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        // SAFETY: attached, with two alive objects.
        unsafe {
            owned(
                slf.py(),
                crate::ops::Py_nb_multiply(slf.as_ptr(), other.as_ptr()),
            )
        }
    }

    fn __rmul__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        // SAFETY: as above.
        unsafe {
            owned(
                slf.py(),
                crate::ops::Py_nb_multiply(other.as_ptr(), slf.as_ptr()),
            )
        }
    }

    fn __truediv__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        // SAFETY: attached, with two alive objects.
        unsafe {
            owned(
                slf.py(),
                crate::ops::Py_nb_true_divide(slf.as_ptr(), other.as_ptr()),
            )
        }
    }

    fn __rtruediv__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        // SAFETY: as above.
        unsafe {
            owned(
                slf.py(),
                crate::ops::Py_nb_true_divide(other.as_ptr(), slf.as_ptr()),
            )
        }
    }

    fn __floordiv__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        // SAFETY: attached, with two alive objects.
        unsafe {
            owned(
                slf.py(),
                crate::ops::Py_nb_floor_divide(slf.as_ptr(), other.as_ptr()),
            )
        }
    }

    fn __rfloordiv__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        // SAFETY: as above.
        unsafe {
            owned(
                slf.py(),
                crate::ops::Py_nb_floor_divide(other.as_ptr(), slf.as_ptr()),
            )
        }
    }

    fn __mod__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        // SAFETY: attached, with two alive objects.
        unsafe {
            owned(
                slf.py(),
                crate::ops::Py_nb_remainder(slf.as_ptr(), other.as_ptr()),
            )
        }
    }

    fn __rmod__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        // SAFETY: as above.
        unsafe {
            owned(
                slf.py(),
                crate::ops::Py_nb_remainder(other.as_ptr(), slf.as_ptr()),
            )
        }
    }

    fn __and__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        // SAFETY: attached, with two alive objects.
        unsafe {
            owned(
                slf.py(),
                crate::ops::Py_nb_and(slf.as_ptr(), other.as_ptr()),
            )
        }
    }

    fn __rand__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        // SAFETY: as above.
        unsafe {
            owned(
                slf.py(),
                crate::ops::Py_nb_and(other.as_ptr(), slf.as_ptr()),
            )
        }
    }

    fn __or__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        // SAFETY: attached, with two alive objects.
        unsafe { owned(slf.py(), crate::ops::Py_nb_or(slf.as_ptr(), other.as_ptr())) }
    }

    fn __ror__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        // SAFETY: as above.
        unsafe { owned(slf.py(), crate::ops::Py_nb_or(other.as_ptr(), slf.as_ptr())) }
    }

    fn __xor__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        // SAFETY: attached, with two alive objects.
        unsafe {
            owned(
                slf.py(),
                crate::ops::Py_nb_xor(slf.as_ptr(), other.as_ptr()),
            )
        }
    }

    fn __rxor__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        // SAFETY: as above.
        unsafe {
            owned(
                slf.py(),
                crate::ops::Py_nb_xor(other.as_ptr(), slf.as_ptr()),
            )
        }
    }

    fn __lshift__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        // SAFETY: attached, with two alive objects.
        unsafe {
            owned(
                slf.py(),
                crate::ops::Py_nb_lshift(slf.as_ptr(), other.as_ptr()),
            )
        }
    }

    fn __rlshift__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        // SAFETY: as above.
        unsafe {
            owned(
                slf.py(),
                crate::ops::Py_nb_lshift(other.as_ptr(), slf.as_ptr()),
            )
        }
    }

    fn __rshift__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        // SAFETY: attached, with two alive objects.
        unsafe {
            owned(
                slf.py(),
                crate::ops::Py_nb_rshift(slf.as_ptr(), other.as_ptr()),
            )
        }
    }

    fn __rrshift__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        // SAFETY: as above.
        unsafe {
            owned(
                slf.py(),
                crate::ops::Py_nb_rshift(other.as_ptr(), slf.as_ptr()),
            )
        }
    }

    fn __matmul__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        // SAFETY: attached, with two alive objects.
        unsafe {
            owned(
                slf.py(),
                crate::ops::Py_nb_matrix_multiply(slf.as_ptr(), other.as_ptr()),
            )
        }
    }

    fn __rmatmul__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        // SAFETY: as above.
        unsafe {
            owned(
                slf.py(),
                crate::ops::Py_nb_matrix_multiply(other.as_ptr(), slf.as_ptr()),
            )
        }
    }

    fn __divmod__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        // SAFETY: attached, with two alive objects.
        unsafe {
            owned(
                slf.py(),
                crate::ops::Py_nb_divmod(slf.as_ptr(), other.as_ptr()),
            )
        }
    }

    fn __rdivmod__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        // SAFETY: as above.
        unsafe {
            owned(
                slf.py(),
                crate::ops::Py_nb_divmod(other.as_ptr(), slf.as_ptr()),
            )
        }
    }

    fn __iadd__(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> PyResult<()> {
        // SAFETY: as above.
        unsafe {
            owned(
                slf.py(),
                crate::ops::Py_nb_inplace_add(slf.as_ptr(), other.as_ptr()),
            )
            .map(drop)
        }
    }

    fn __isub__(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> PyResult<()> {
        // SAFETY: as above.
        unsafe {
            owned(
                slf.py(),
                crate::ops::Py_nb_inplace_subtract(slf.as_ptr(), other.as_ptr()),
            )
            .map(drop)
        }
    }

    fn __imul__(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> PyResult<()> {
        // SAFETY: as above.
        unsafe {
            owned(
                slf.py(),
                crate::ops::Py_nb_inplace_multiply(slf.as_ptr(), other.as_ptr()),
            )
            .map(drop)
        }
    }

    fn __itruediv__(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> PyResult<()> {
        // SAFETY: as above.
        unsafe {
            owned(
                slf.py(),
                crate::ops::Py_nb_inplace_true_divide(slf.as_ptr(), other.as_ptr()),
            )
            .map(drop)
        }
    }

    fn __ifloordiv__(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> PyResult<()> {
        // SAFETY: as above.
        unsafe {
            owned(
                slf.py(),
                crate::ops::Py_nb_inplace_floor_divide(slf.as_ptr(), other.as_ptr()),
            )
            .map(drop)
        }
    }

    fn __imod__(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> PyResult<()> {
        // SAFETY: as above.
        unsafe {
            owned(
                slf.py(),
                crate::ops::Py_nb_inplace_remainder(slf.as_ptr(), other.as_ptr()),
            )
            .map(drop)
        }
    }

    fn __iand__(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> PyResult<()> {
        // SAFETY: as above.
        unsafe {
            owned(
                slf.py(),
                crate::ops::Py_nb_inplace_and(slf.as_ptr(), other.as_ptr()),
            )
            .map(drop)
        }
    }

    fn __ior__(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> PyResult<()> {
        // SAFETY: as above.
        unsafe {
            owned(
                slf.py(),
                crate::ops::Py_nb_inplace_or(slf.as_ptr(), other.as_ptr()),
            )
            .map(drop)
        }
    }

    fn __ixor__(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> PyResult<()> {
        // SAFETY: as above.
        unsafe {
            owned(
                slf.py(),
                crate::ops::Py_nb_inplace_xor(slf.as_ptr(), other.as_ptr()),
            )
            .map(drop)
        }
    }

    fn __ilshift__(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> PyResult<()> {
        // SAFETY: as above.
        unsafe {
            owned(
                slf.py(),
                crate::ops::Py_nb_inplace_lshift(slf.as_ptr(), other.as_ptr()),
            )
            .map(drop)
        }
    }

    fn __irshift__(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> PyResult<()> {
        // SAFETY: as above.
        unsafe {
            owned(
                slf.py(),
                crate::ops::Py_nb_inplace_rshift(slf.as_ptr(), other.as_ptr()),
            )
            .map(drop)
        }
    }

    fn __imatmul__(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> PyResult<()> {
        // SAFETY: as above.
        unsafe {
            owned(
                slf.py(),
                crate::ops::Py_nb_inplace_matrix_multiply(slf.as_ptr(), other.as_ptr()),
            )
            .map(drop)
        }
    }

    fn __neg__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        // SAFETY: as above.
        unsafe { owned(slf.py(), crate::ops::Py_nb_negative(slf.as_ptr())) }
    }

    fn __pos__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        // SAFETY: as above.
        unsafe { owned(slf.py(), crate::ops::Py_nb_positive(slf.as_ptr())) }
    }

    fn __abs__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        // SAFETY: as above.
        unsafe { owned(slf.py(), crate::ops::Py_nb_absolute(slf.as_ptr())) }
    }

    fn __invert__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        // SAFETY: as above.
        unsafe { owned(slf.py(), crate::ops::Py_nb_invert(slf.as_ptr())) }
    }

    fn __pow__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
        modulo: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let modulo = modulo.map_or_else(|| slf.py().None().into_bound(slf.py()), |m| m.clone());
        // SAFETY: as above.
        unsafe {
            owned(
                slf.py(),
                crate::ops::Py_nb_power(slf.as_ptr(), other.as_ptr(), modulo.as_ptr()),
            )
        }
    }

    fn __rpow__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
        modulo: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let modulo = modulo.map_or_else(|| slf.py().None().into_bound(slf.py()), |m| m.clone());
        // SAFETY: as above.
        unsafe {
            owned(
                slf.py(),
                crate::ops::Py_nb_power(other.as_ptr(), slf.as_ptr(), modulo.as_ptr()),
            )
        }
    }

    fn __ipow__(
        slf: &Bound<'_, Self>,
        other: &Bound<'_, PyAny>,
        _modulo: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        // SAFETY: as above.
        unsafe {
            owned(
                slf.py(),
                crate::ops::inplace_power(slf.as_ptr(), other.as_ptr()),
            )
            .map(drop)
        }
    }

    fn __richcmp__<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
        op: pyo3::basic::CompareOp,
    ) -> PyResult<Bound<'py, PyAny>> {
        use pyo3::basic::CompareOp::*;
        let op = match op {
            Lt => ffi::Py_LT,
            Le => ffi::Py_LE,
            Eq => ffi::Py_EQ,
            Ne => ffi::Py_NE,
            Gt => ffi::Py_GT,
            Ge => ffi::Py_GE,
        };
        // SAFETY: as above.
        unsafe {
            owned(
                slf.py(),
                crate::ops::Py_tp_richcompare(slf.as_ptr(), other.as_ptr(), op),
            )
        }
    }

    fn __getitem__<'py>(
        slf: &Bound<'py, Self>,
        key: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        if let Some(result) = Self::basic(slf, key)? {
            return Ok(result);
        }
        // SAFETY: as above.
        unsafe {
            owned(
                slf.py(),
                crate::ops::Py_mp_subscript(slf.as_ptr(), key.as_ptr()),
            )
        }
    }

    fn __setitem__(
        slf: &Bound<'_, Self>,
        key: &Bound<'_, PyAny>,
        value: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let py = slf.py();
        let target = {
            let me = slf.borrow();
            if me.inner.is_writeable() && !matches!(me.inner.dtype(), DType::Opaque { .. }) {
                Self::basic_view(&me.inner, py, key)?.map(|(t, _)| t)
            } else {
                None
            }
        };
        if let Some(target) = target
            && assign_dyn(py, &target, value)
        {
            return Ok(());
        }
        // SAFETY: as above.
        let done =
            unsafe { crate::ops::Py_mp_ass_subscript(slf.as_ptr(), key.as_ptr(), value.as_ptr()) };
        if done < 0 {
            Err(PyErr::fetch(py))
        } else {
            Ok(())
        }
    }

    fn __delitem__(slf: &Bound<'_, Self>, key: &Bound<'_, PyAny>) -> PyResult<()> {
        // SAFETY: as above; a null value deletes.
        let done = unsafe {
            crate::ops::Py_mp_ass_subscript(slf.as_ptr(), key.as_ptr(), std::ptr::null_mut())
        };
        if done < 0 {
            Err(PyErr::fetch(slf.py()))
        } else {
            Ok(())
        }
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
        // What was given as `out=` comes back as itself.
        let mut seen = Vec::new();
        if let Some(out) = kwargs.map(|k| k.get_item("out")).transpose()?.flatten() {
            keep_out(&out, &mut seen);
        }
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
        from_numpy(py, &result, &seen)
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
            return wrap(py, &copy, &Vec::new());
        }
        let mut copy = self.with(py, self.inner.copy(order));
        copy.owns = true;
        Ok(Bound::new(py, copy)?.into_any())
    }

    /// NumPy's `resize`, in place. Only an array that owns its memory may change its size.
    #[pyo3(signature = (*shape, refcheck = true))]
    fn resize(slf: &Bound<'_, Self>, shape: &Bound<'_, PyTuple>, refcheck: bool) -> PyResult<()> {
        let py = slf.py();
        // NumPy reads the shape, and grows a copy of the elements the way it grows its own.
        // ponytail: the grown array lives in NumPy's memory; numers' own when it can grow it.
        let kwargs = PyDict::new(py);
        kwargs.set_item("refcheck", false)?;
        let grown = slf.borrow().view(py)?.call_method1("copy", ("K",))?;
        grown.call_method("resize", shape, Some(&kwargs))?;
        let grown = wrap(py, &grown, &Vec::new())?.cast_into::<NativeArray>()?;
        let mut me = slf.borrow_mut();
        let mut grown = grown.borrow_mut();
        if grown.inner.len() == me.inner.len()
            && let Some(inner) = me.inner.reshape(grown.inner.shape())
        {
            me.inner = inner; // the same memory in another shape, like NumPy
            me.view = PyOnceLock::new();
            return Ok(());
        }
        if !me.owns {
            return Err(PyValueError::new_err(
                "cannot resize this array: it does not own its data",
            ));
        }
        // ponytail: `refcheck` is not checked. Views keep the old memory alive, so growing is
        // safe; NumPy's count of references would refuse where others still hold the array.
        let _ = refcheck;
        std::mem::swap(&mut me.inner, &mut grown.inner);
        std::mem::swap(&mut me.descr, &mut grown.descr);
        std::mem::swap(&mut me.view, &mut grown.view);
        Ok(())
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
            base: None,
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

/// A new reference from `crate::ops` as a result: an error if it is null.
///
/// # Safety
/// Attached to Python; `p` is null with an error set, or a new reference.
unsafe fn owned(py: Python<'_>, p: *mut ffi::PyObject) -> PyResult<Bound<'_, PyAny>> {
    // Rust code written for `Array` makes NumPy's views of its inputs, which become ours here.
    unsafe { from_numpy(py, &Bound::from_owned_ptr_or_err(py, p)?, &Vec::new()) }
}

/// The functions behind the methods of `Array` that [`attach_methods`] gives numers arrays.
static METHODS: std::sync::OnceLock<Vec<ffi::PyCFunctionFastWithKeywords>> =
    std::sync::OnceLock::new();

/// Method `I` of [`METHODS`], with NumPy's arrays in its result as numers arrays.
unsafe extern "C" fn method<const I: usize>(
    this: *mut ffi::PyObject,
    args: *const *mut ffi::PyObject,
    nargs: ffi::Py_ssize_t,
    names: *mut ffi::PyObject,
) -> *mut ffi::PyObject {
    // SAFETY: Python calls methods while attached, with what the method takes.
    unsafe {
        let py = Python::assume_attached();
        let mut seen = Vec::new();
        let count = if names.is_null() {
            0
        } else {
            ffi::PyTuple_Size(names)
        };
        for i in 0..count {
            if ffi::PyUnicode_CompareWithASCIIString(
                ffi::PyTuple_GetItem(names, i),
                c"out".as_ptr(),
            ) == 0
            {
                keep_out(
                    &Bound::from_borrowed_ptr(py, *args.offset(nargs + i)),
                    &mut seen,
                );
            }
        }
        let result =
            METHODS.get().expect("set before the methods exist")[I](this, args, nargs, names);
        let Some(result) = Bound::from_owned_ptr_or_opt(py, result) else {
            return std::ptr::null_mut();
        };
        from_numpy(py, &result, &seen).map_or_else(
            |e| {
                e.restore(py);
                std::ptr::null_mut()
            },
            Bound::into_ptr,
        )
    }
}

/// One [`method`] for each of up to 64 methods.
const TRAMPOLINES: [ffi::PyCFunctionFastWithKeywords; 64] = [
    method::<0>,
    method::<1>,
    method::<2>,
    method::<3>,
    method::<4>,
    method::<5>,
    method::<6>,
    method::<7>,
    method::<8>,
    method::<9>,
    method::<10>,
    method::<11>,
    method::<12>,
    method::<13>,
    method::<14>,
    method::<15>,
    method::<16>,
    method::<17>,
    method::<18>,
    method::<19>,
    method::<20>,
    method::<21>,
    method::<22>,
    method::<23>,
    method::<24>,
    method::<25>,
    method::<26>,
    method::<27>,
    method::<28>,
    method::<29>,
    method::<30>,
    method::<31>,
    method::<32>,
    method::<33>,
    method::<34>,
    method::<35>,
    method::<36>,
    method::<37>,
    method::<38>,
    method::<39>,
    method::<40>,
    method::<41>,
    method::<42>,
    method::<43>,
    method::<44>,
    method::<45>,
    method::<46>,
    method::<47>,
    method::<48>,
    method::<49>,
    method::<50>,
    method::<51>,
    method::<52>,
    method::<53>,
    method::<54>,
    method::<55>,
    method::<56>,
    method::<57>,
    method::<58>,
    method::<59>,
    method::<60>,
    method::<61>,
    method::<62>,
    method::<63>,
];

/// The methods of `numers.Array` that are written in Rust (`sum`, `dot`, `astype`, ...), on
/// numers arrays too: they read them as they are.
pub fn attach_methods(py: Python<'_>) -> PyResult<()> {
    let t = types(py);
    let ty = py.get_type::<NativeArray>();
    let defs: Vec<_> = t
        .method_defs()
        // SAFETY: the names of the definitions are C strings that live as long as the types.
        .filter(|d| {
            !unsafe { CStr::from_ptr(d.ml_name) }
                .to_bytes()
                .starts_with(b"__array_")
        })
        .collect();
    assert!(
        defs.len() <= TRAMPOLINES.len(),
        "more methods than trampolines"
    );
    // SAFETY: `Array`'s methods are all METH_FASTCALL | METH_KEYWORDS.
    let functions = defs
        .iter()
        .map(|d| unsafe { d.ml_meth.PyCFunctionFastWithKeywords })
        .collect();
    if METHODS.set(functions).is_err() {
        return Ok(()); // a second module object: the type has them already
    }
    for (i, def) in defs.into_iter().enumerate() {
        let ours = Box::leak(Box::new(ffi::PyMethodDef {
            ml_meth: ffi::PyMethodDefPointer {
                PyCFunctionFastWithKeywords: TRAMPOLINES[i],
            },
            ..*def
        }));
        // SAFETY: attached; `ours` lives forever; a new reference to a method descriptor.
        let descr = unsafe {
            Bound::from_owned_ptr_or_err(py, ffi::PyDescr_NewMethod(t.native_type, ours))?
        };
        // SAFETY: as above.
        let name = unsafe { CStr::from_ptr(def.ml_name) }
            .to_str()
            .expect("names are ASCII");
        ty.setattr(name, descr)?;
    }
    Ok(())
}

/// A result of NumPy's with its arrays as numers arrays on the same memory. Steals `result`;
/// null stays null.
///
/// # Safety
/// Attached to Python.
pub unsafe fn ours(py: Python<'_>, result: *mut ffi::PyObject) -> *mut ffi::PyObject {
    unsafe {
        let Some(result) = Bound::from_owned_ptr_or_opt(py, result) else {
            return std::ptr::null_mut();
        };
        from_numpy(py, &result, &Vec::new()).map_or_else(
            |e| {
                e.restore(py);
                std::ptr::null_mut()
            },
            Bound::into_ptr,
        )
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
pub fn wrap<'py>(
    py: Python<'py>,
    a: &Bound<'py, PyAny>,
    seen: &Seen,
) -> PyResult<Bound<'py, PyAny>> {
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
        // Only NumPy's own dtype of a type number is that type: others have fields, another byte
        // order or metadata, which numers leaves to NumPy as opaque bytes.
        let known = from_type_num((*descr).fields.type_num).filter(|_| {
            let builtin = PY_ARRAY_API.PyArray_DescrFromType(py, (*descr).fields.type_num);
            ffi::Py_XDECREF(builtin.cast()); // NumPy keeps its builtin dtypes forever
            builtin == descr
        });
        // An array of NumPy's on numers' memory: the `Memory` at the end of its bases. On the
        // way, the numers array whose memory it views: a view that stood for one, or one itself.
        let mut base = f.base;
        let (mut ours, mut owner) = (None, None);
        while !base.is_null() {
            if owner.is_none() {
                owner = seen
                    .iter()
                    .find(|(view, _)| *view == base)
                    .map(|(_, n)| n.bind(py).clone());
            }
            if let Ok(m) = Borrowed::from_ptr(py, base).cast::<Memory>() {
                ours = Some(m.get().0.clone());
                break;
            }
            if let Ok(n) = Borrowed::from_ptr(py, base).cast::<NativeArray>() {
                ours = Some(n.borrow().inner.storage().clone());
                owner.get_or_insert(n.to_owned().into_any());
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
        let base = owner.filter(|_| !owns).map(|o| base_of(&o));
        Ok(Bound::new(
            py,
            NativeArray {
                inner,
                descr,
                view,
                owns,
                base,
            },
        )?
        .into_any())
    }
}

/// `a` as a numers array on the same memory, or `a` itself if it is not a NumPy array.
#[pyfunction]
pub fn _wrap<'py>(py: Python<'py>, a: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    wrap(py, a, &Vec::new())
}

/// What a view of numers array `a` has for base: `a`, or the array that `a` views.
fn base_of(a: &Bound<'_, PyAny>) -> Py<PyAny> {
    let base = a.cast::<NativeArray>().ok().and_then(|n| {
        let n = n.borrow();
        n.base.as_ref().map(|b| b.clone_ref(a.py()))
    });
    base.unwrap_or_else(|| a.clone().unbind())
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

/// `seen` with NumPy's view of `x`, if `x` is a numers array that has made one: Rust code that
/// goes through NumPy works on that view, and what NumPy makes of it views `x`.
pub fn keep_view(x: &Bound<'_, PyAny>, seen: &mut Seen) {
    if let Ok(a) = x.cast::<NativeArray>()
        && let Some(view) = a.borrow().view.get(x.py())
    {
        seen.push((view.as_ptr(), x.clone().unbind()));
    }
}

/// `seen` with what was given as `out=`, one array or a tuple of them, standing for itself: the
/// caller gets that very object back, even a `numpy.ndarray`.
pub fn keep_out(out: &Bound<'_, PyAny>, seen: &mut Seen) {
    match out.cast::<PyTuple>() {
        Ok(items) => seen.extend(items.iter().map(|x| (x.as_ptr(), x.unbind()))),
        Err(_) => seen.push((out.as_ptr(), out.clone().unbind())),
    }
}

/// `x` with numers arrays and dtypes as NumPy's, in tuples, lists and dicts too. Each view is
/// remembered in `seen`, so that [`from_numpy`] gives the very array it stood for.
pub fn to_numpy<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    seen: &mut Seen,
) -> PyResult<Bound<'py, PyAny>> {
    to_numpy_inner(py, x, seen, 0)
}

fn to_numpy_inner<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    seen: &mut Seen,
    depth: usize,
) -> PyResult<Bound<'py, PyAny>> {
    if depth >= 64 {
        return Ok(x.clone());
    }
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
            let n = to_numpy_inner(py, item, seen, depth + 1)?;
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
            new.set_item(k, to_numpy_inner(py, &v, seen, depth + 1)?)?;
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
    from_numpy_inner(py, x, seen, 0)
}

fn from_numpy_inner<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    seen: &Seen,
    depth: usize,
) -> PyResult<Bound<'py, PyAny>> {
    if depth >= 64 {
        return Ok(x.clone());
    }
    let t = types(py);
    // SAFETY: a type check of a valid object.
    if unsafe { fields(t, x.as_ptr()) }.is_some() {
        // A numers array made around one of the arrays in `seen` stands for it too.
        let around = x
            .cast::<NativeArray>()
            .ok()
            .and_then(|a| a.borrow().view.get(py).map(|v| v.as_ptr()));
        if let Some((_, ours)) = seen
            .iter()
            .find(|(view, _)| *view == x.as_ptr() || around == Some(*view))
        {
            return Ok(ours.bind(py).clone());
        }
        return wrap(py, x, seen);
    }
    if let Ok(tuple) = x.cast::<PyTuple>() {
        let items = tuple
            .iter()
            .map(|item| from_numpy_inner(py, &item, seen, depth + 1))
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
            .map(|item| from_numpy_inner(py, &item, seen, depth + 1))
            .collect::<PyResult<Vec<_>>>()?;
        return Ok(PyList::new(py, items)?.into_any());
    }
    Ok(x.clone())
}
