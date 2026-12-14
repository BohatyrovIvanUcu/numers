//! NumPy functions that are not ported yet, made to return `Array`s.

use pyo3::exceptions::PyAttributeError;
use pyo3::ffi::{self, PyObject};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use crate::array::{Types, adopt, types};

/// Calls a NumPy function and turns the new arrays it returns into `Array`s.
#[pyclass(frozen, dict, weakref, module = "rumpy")]
pub struct Function {
    func: Py<PyAny>,
    name: String,
}

#[pymethods]
impl Function {
    #[new]
    fn new(func: Py<PyAny>, name: String) -> Self {
        Function { func, name }
    }

    #[pyo3(signature = (*args, **kwargs))]
    fn __call__<'py>(
        &self,
        args: &Bound<'py, PyTuple>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let result = self.func.bind(args.py()).call(args, kwargs)?;
        // SAFETY: `result` is a valid object and we are attached.
        unsafe { adopt_all(types(args.py()), result.as_ptr()) };
        Ok(result)
    }

    /// Anything else, such as `__wrapped__` details, comes from the NumPy function.
    fn __getattr__<'py>(&self, py: Python<'py>, name: &str) -> PyResult<Bound<'py, PyAny>> {
        if name == "__isabstractmethod__" {
            return Err(PyAttributeError::new_err(name.to_owned()));
        }
        self.func.bind(py).getattr(name)
    }

    /// Binds like the original: Python functions become methods in a class body, builtins do not.
    fn __get__<'py>(
        slf: Bound<'py, Self>,
        obj: Option<Bound<'py, PyAny>>,
        _class: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        match obj {
            Some(obj) if slf.get().func.bind(slf.py()).get_type().hasattr("__get__")? => {
                slf.py().import("types")?.getattr("MethodType")?.call1((slf, obj))
            }
            _ => Ok(slf.into_any()),
        }
    }

    /// Pickled by name, like any function.
    fn __reduce__(&self) -> &str {
        &self.name
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(self.func.bind(py).repr()?.to_string())
    }
}

/// Adopts the array, or the arrays directly inside a new tuple or list.
unsafe fn adopt_all(t: &Types, obj: *mut PyObject) {
    unsafe {
        adopt(t, obj);
        if ffi::Py_REFCNT(obj) != 1 {
            return;
        }
        if ffi::PyTuple_Check(obj) != 0 {
            for i in 0..ffi::PyTuple_Size(obj) {
                adopt(t, ffi::PyTuple_GetItem(obj, i));
            }
        } else if ffi::PyList_Check(obj) != 0 {
            for i in 0..ffi::PyList_Size(obj) {
                adopt(t, ffi::PyList_GetItem(obj, i));
            }
        }
    }
}
