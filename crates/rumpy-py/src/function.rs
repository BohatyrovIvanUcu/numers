//! NumPy functions, made to return `Array`s.

use pyo3::exceptions::PyAttributeError;
use pyo3::ffi::PyObject;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use crate::array::{Types, adopt_all, types};
use crate::select;

/// Calls a NumPy function and turns the new arrays it returns into `Array`s.
#[pyclass(frozen, dict, weakref, module = "rumpy")]
pub struct Function {
    func: Py<PyAny>,
    name: String,
    /// The function has a `subok` parameter that decides whether an `Array` may stay itself.
    subok: bool,
    /// Runs the function in Rust if it can.
    rust: Option<Rust>,
}

type Rust = unsafe fn(Python<'_>, &Types, &[*mut PyObject]) -> Option<*mut PyObject>;

#[pymethods]
impl Function {
    #[new]
    #[pyo3(signature = (func, name, subok = false))]
    fn new(py: Python<'_>, func: Py<PyAny>, name: String, subok: bool) -> PyResult<Self> {
        let is_where = name == "where" && func.is(&py.import("numpy")?.getattr("where")?);
        Ok(Function {
            func,
            name,
            subok,
            rust: is_where.then_some(select::where_),
        })
    }

    #[pyo3(signature = (*args, **kwargs))]
    fn __call__<'py>(
        &self,
        args: &Bound<'py, PyTuple>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let py = args.py();
        let t = types(py);
        if let Some(rust) = self.rust
            && kwargs.is_none()
        {
            let args: Vec<_> = args.iter_borrowed().map(|x| x.as_ptr()).collect();
            // SAFETY: `args` holds valid objects; a non-null result is a reference we own.
            unsafe {
                if let Some(result) = rust(py, t, &args) {
                    return Bound::from_owned_ptr_or_err(py, result);
                }
            }
        }
        let func = self.func.bind(py);
        let result = if self.subok && args.get_item(0).is_ok_and(|a| a.get_type_ptr() == t.array) {
            let kwargs = kwargs.map_or_else(|| Ok(PyDict::new(py)), |k| k.copy())?;
            kwargs.set_item("subok", true)?;
            func.call(args, Some(&kwargs))?
        } else {
            func.call(args, kwargs)?
        };
        // SAFETY: `result` is a valid object and we are attached.
        unsafe { adopt_all(t, result.as_ptr()) };
        Ok(result)
    }

    /// Everything else comes from the NumPy function. `inspect.signature` follows `__wrapped__`.
    fn __getattr__<'py>(&self, py: Python<'py>, name: &str) -> PyResult<Bound<'py, PyAny>> {
        if name == "__isabstractmethod__" {
            return Err(PyAttributeError::new_err(name.to_owned()));
        }
        let func = self.func.bind(py);
        match func.getattr(name) {
            Err(_) if name == "__wrapped__" => Ok(func.clone()),
            result => result,
        }
    }

    /// Binds like the original: Python functions become methods in a class body, builtins do not.
    fn __get__<'py>(
        slf: Bound<'py, Self>,
        obj: Option<Bound<'py, PyAny>>,
        _class: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        match obj {
            Some(obj)
                if slf
                    .get()
                    .func
                    .bind(slf.py())
                    .get_type()
                    .hasattr("__get__")? =>
            {
                slf.py()
                    .import("types")?
                    .getattr("MethodType")?
                    .call1((slf, obj))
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
