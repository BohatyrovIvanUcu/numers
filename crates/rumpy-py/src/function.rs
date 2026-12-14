//! NumPy functions, made to return `Array`s.

use pyo3::exceptions::PyAttributeError;
use pyo3::ffi::PyObject;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use crate::array::{Types, adopt_all, types};
use crate::linalg::{Product, cross, outer, product, product_into};
use crate::reduce::norm;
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

type Rust = unsafe fn(
    Python<'_>,
    &Types,
    &[*mut PyObject],
    Option<&Bound<'_, PyDict>>,
) -> Option<*mut PyObject>;

/// Where `numpy` keeps a function, and what replaces it. `None` means that NumPy has to do it.
const PORTED: &[(&str, &str, Rust)] = &[
    ("numpy", "where", |py, t, args, kwargs| unsafe {
        kwargs.is_none().then(|| select::where_(py, t, args))?
    }),
    ("numpy", "dot", |py, t, args, kwargs| unsafe {
        let out = match (args.get(2), kwargs) {
            (Some(&out), None) => Some(out),
            (None, Some(k)) if k.len() == 1 => Some(k.get_item("out").ok()??.as_ptr()),
            (None, None) => None,
            _ => return None,
        };
        match out {
            Some(out) => product_into(py, t, Product::Dot, args.get(..2)?, out),
            None => product(py, t, Product::Dot, args),
        }
    }),
    ("numpy", "inner", |py, t, args, kwargs| unsafe {
        kwargs
            .is_none()
            .then(|| product(py, t, Product::Inner, args))?
    }),
    ("numpy", "vdot", |py, t, args, kwargs| unsafe {
        kwargs
            .is_none()
            .then(|| product(py, t, Product::Vdot, args))?
    }),
    ("numpy", "outer", |py, t, args, kwargs| unsafe {
        kwargs.is_none().then(|| outer(py, t, args))?
    }),
    ("numpy", "cross", |py, t, args, kwargs| unsafe {
        kwargs.is_none().then(|| cross(py, t, args))?
    }),
    ("numpy.linalg", "norm", norm),
];

#[pymethods]
impl Function {
    #[new]
    #[pyo3(signature = (func, name, subok = false))]
    fn new(py: Python<'_>, func: Py<PyAny>, name: String, subok: bool) -> PyResult<Self> {
        let mut rust = None;
        for &(module, ported, f) in PORTED {
            if name == ported && func.is(&py.import(module)?.getattr(ported)?) {
                rust = Some(f);
            }
        }
        Ok(Function {
            func,
            name,
            subok,
            rust,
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
        if let Some(result) = self.run(args, kwargs) {
            return result;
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

    /// For the tests: whether this call is computed here rather than by NumPy.
    #[pyo3(signature = (*args, **kwargs))]
    fn _in_rust(
        &self,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<bool> {
        Ok(self.run(args, kwargs).transpose()?.is_some())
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

impl Function {
    fn run<'py>(
        &self,
        args: &Bound<'py, PyTuple>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> Option<PyResult<Bound<'py, PyAny>>> {
        let py = args.py();
        let rust = self.rust?;
        let args: Vec<_> = args.iter_borrowed().map(|x| x.as_ptr()).collect();
        // SAFETY: `args` holds valid objects; a non-null result is a reference we own.
        unsafe {
            let result = rust(py, types(py), &args, kwargs)?;
            Some(Bound::from_owned_ptr_or_err(py, result))
        }
    }
}
