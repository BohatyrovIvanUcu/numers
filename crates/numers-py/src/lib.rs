//! Python bindings: a subclass of `numpy.ndarray` whose ported operations run in Rust.

mod array;
mod bridge;
mod complex_fn;
mod create_fn;
mod decompose;
mod extra_fn;
mod fft_fn;
mod function;
mod index;
mod linalg;
mod linalg_fn;
mod manip_fn;
mod math_fn;
mod nan_fn;
mod native;
mod operand;
mod ops;
mod random_fn;
mod reduce;
mod select;
mod shape_fn;
mod sort;
mod ufunc;

use pyo3::prelude::*;

#[pymodule]
fn _numers(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("Array", array::create_type(m.py())?)?;
    m.add_class::<function::Function>()?;
    // Not `add_class`: that would name it `Array` here, which is the ndarray subclass.
    m.add("NativeArray", m.py().get_type::<native::NativeArray>())?;
    native::attach_methods(m.py())?;
    m.add("dtype", m.py().get_type::<native::PyDType>())?;
    m.add_function(wrap_pyfunction!(native::_wrap, m)?)?;
    m.add_function(wrap_pyfunction!(native::_to_numpy, m)?)?;
    m.add_function(wrap_pyfunction!(native::_from_numpy, m)?)?;
    m.add("native", array::types(m.py()).native)?;
    m.add_class::<random_fn::PyGenerator>()?;
    m.add_class::<random_fn::PyPcg64>()?;
    m.add_class::<random_fn::PySeedSequence>()?;
    m.add_function(wrap_pyfunction!(reduce::_reduces_in_rust, m)?)?;
    m.add_function(wrap_pyfunction!(reduce::_reduce_by_core, m)?)?;
    m.add_function(wrap_pyfunction!(ops::_ops_by_core, m)?)?;
    m.add_function(wrap_pyfunction!(shape_fn::_shape_by_core, m)?)?;
    m.add_function(wrap_pyfunction!(manip_fn::_manip_core_calls, m)?)?;
    m.add_function(wrap_pyfunction!(ufunc::_by_core, m)?)?;
    m.add_function(wrap_pyfunction!(linalg::_linalg_by_core, m)?)?;
    m.add_function(wrap_pyfunction!(ufunc::_ran_in_rust, m)?)
}
