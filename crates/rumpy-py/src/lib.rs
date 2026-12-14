//! Python bindings: a subclass of `numpy.ndarray` whose ported operators run in Rust.

mod add;
mod array;
mod function;

use pyo3::prelude::*;

#[pymodule]
fn _rumpy(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("Array", array::create_type(m.py())?)?;
    m.add_class::<function::Function>()?;
    m.add_function(wrap_pyfunction!(add::_ran_in_rust, m)?)
}
