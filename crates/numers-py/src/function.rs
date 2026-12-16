//! NumPy functions, made to return `Array`s.

use std::ffi::CStr;
use std::ptr::null_mut;

use pyo3::exceptions::PyAttributeError;
use pyo3::ffi::{self, PyObject};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use crate::array::{Types, adopt_all, types};
use crate::linalg::{Product, cross, outer, product, product_into, via_method};
use crate::native::{from_numpy, keep_out, keep_view, to_numpy};
use crate::reduce::{norm, replace};
use crate::select;
use crate::{
    complex_fn, create_fn, decompose, extra_fn, fft_fn, index, linalg_fn, manip_fn, math_fn,
    nan_fn, random_fn, shape_fn, sort,
};

/// Calls a NumPy function and turns the new arrays it returns into `Array`s.
#[pyclass(frozen, dict, weakref, module = "numers")]
pub struct Function {
    func: Py<PyAny>,
    name: String,
    /// The function has a `subok` parameter that decides whether an `Array` may stay itself.
    subok: bool,
    /// Runs the function in Rust if it can.
    rust: Option<Rust>,
}

/// The names and values of the keyword arguments.
pub type Named = [(*mut PyObject, *mut PyObject)];

/// Gets the positional arguments, for a method with the array in front, and the named ones.
pub type Rust = unsafe fn(Python<'_>, &Types, &[*mut PyObject], &Named) -> Option<*mut PyObject>;

/// The values of `names`, null for those that are not given. The first `positional` of them may be
/// given without their name. `None` if there are others.
pub unsafe fn arguments<const N: usize>(
    names: [&CStr; N],
    positional: usize,
    args: &[*mut PyObject],
    named: &Named,
) -> Option<[*mut PyObject; N]> {
    let mut values = [null_mut(); N];
    values[..positional]
        .get_mut(..args.len())?
        .copy_from_slice(args);
    for &(name, value) in named {
        let is =
            |n: &&CStr| unsafe { ffi::PyUnicode_CompareWithASCIIString(name, n.as_ptr()) == 0 };
        let slot = &mut values[names.iter().position(is)?];
        if !slot.is_null() {
            return None; // given twice
        }
        *slot = value;
    }
    Some(values)
}

/// Where `numpy` keeps a function, and what replaces it. `None` means that NumPy has to do it.
const PORTED: &[(&str, &str, Rust)] = &[
    ("numpy", "where", |py, t, args, named| unsafe {
        named.is_empty().then(|| select::where_(py, t, args))?
    }),
    ("numpy", "clip", |py, t, args, named| unsafe {
        let [a, a_min, a_max, out, min, max] = arguments(
            [c"a", c"a_min", c"a_max", c"out", c"min", c"max"],
            4,
            args,
            named,
        )?;
        if a.is_null() {
            return None;
        }
        let has_amin = !a_min.is_null();
        let has_amax = !a_max.is_null();
        let has_min = !min.is_null();
        let has_max = !max.is_null();
        let (lo, hi) = if has_amin && has_amax && !has_min && !has_max {
            (a_min, a_max)
        } else if !has_amin && !has_amax {
            (min, max)
        } else {
            return None;
        };
        select::clip_fn(py, t, a, lo, hi, out)
    }),
    ("numpy", "dot", |py, t, args, named| unsafe {
        let [a, b, out] = arguments([c"a", c"b", c"out"], 3, args, named)?;
        if a.is_null() || b.is_null() {
            return None;
        }
        if out.is_null() {
            return product(py, t, Product::Dot, &[a, b]);
        }
        product_into(py, t, Product::Dot, &[a, b], out)
    }),
    ("numpy", "inner", |py, t, args, named| unsafe {
        named
            .is_empty()
            .then(|| product(py, t, Product::Inner, args))?
    }),
    ("numpy", "vdot", |py, t, args, named| unsafe {
        named
            .is_empty()
            .then(|| product(py, t, Product::Vdot, args))?
    }),
    ("numpy", "outer", |py, t, args, named| unsafe {
        named.is_empty().then(|| outer(py, t, args))?
    }),
    ("numpy", "cross", |py, t, args, named| unsafe {
        named.is_empty().then(|| cross(py, t, args))?
    }),
    ("numpy.linalg", "norm", norm),
    ("numpy.linalg", "solve", decompose::solve),
    ("numpy.linalg", "inv", decompose::inv),
    ("numpy.linalg", "det", decompose::det),
    ("numpy.linalg", "slogdet", decompose::slogdet),
    ("numpy.linalg", "cholesky", decompose::cholesky),
    ("numpy.linalg", "eigh", decompose::eigh),
    ("numpy.linalg", "eigvalsh", decompose::eigvalsh),
    ("numpy.linalg", "svd", decompose::svd),
    ("numpy.linalg", "svdvals", decompose::svdvals),
    ("numpy.linalg", "qr", decompose::qr),
    ("numpy.linalg", "lstsq", decompose::lstsq),
    ("numpy.linalg", "pinv", decompose::pinv),
    ("numpy.linalg", "matrix_rank", decompose::matrix_rank),
    ("numpy", "kron", linalg_fn::kron),
    ("numpy", "tensordot", linalg_fn::tensordot),
    ("numpy", "vecdot", linalg_fn::vecdot),
    ("numpy", "matvec", linalg_fn::matvec),
    ("numpy", "vecmat", linalg_fn::vecmat),
    ("numpy", "einsum", linalg_fn::einsum),
    ("numpy", "einsum_path", linalg_fn::einsum_path),
    ("numpy.linalg", "cond", linalg_fn::cond),
    ("numpy.linalg", "cross", linalg_fn::cross),
    ("numpy.linalg", "diagonal", linalg_fn::diagonal),
    ("numpy.linalg", "eig", linalg_fn::eig),
    ("numpy.linalg", "eigvals", linalg_fn::eigvals),
    ("numpy.linalg", "matmul", linalg_fn::matmul),
    ("numpy.linalg", "matrix_norm", linalg_fn::matrix_norm),
    ("numpy.linalg", "matrix_power", linalg_fn::matrix_power),
    (
        "numpy.linalg",
        "matrix_transpose",
        linalg_fn::matrix_transpose,
    ),
    ("numpy.linalg", "multi_dot", linalg_fn::multi_dot),
    ("numpy.linalg", "outer", linalg_fn::outer),
    ("numpy.linalg", "tensordot", linalg_fn::linalg_tensordot),
    ("numpy.linalg", "tensorinv", linalg_fn::tensorinv),
    ("numpy.linalg", "tensorsolve", linalg_fn::tensorsolve),
    ("numpy.linalg", "trace", linalg_fn::trace),
    ("numpy.linalg", "vecdot", linalg_fn::linalg_vecdot),
    ("numpy.linalg", "vector_norm", linalg_fn::vector_norm),
    ("numpy", "sort", sort::sorted),
    ("numpy", "argsort", sort::argsort),
    ("numpy", "partition", sort::partitioned),
    ("numpy", "argpartition", sort::argpartition),
    ("numpy", "cumsum", sort::cumsum),
    ("numpy", "cumprod", sort::cumprod),
    ("numpy", "searchsorted", sort::searchsorted),
    ("numpy", "median", sort::median),
    ("numpy", "percentile", sort::percentile),
    ("numpy", "quantile", sort::quantile),
    ("numpy", "unique", sort::unique),
    ("numpy", "take", index::take),
    ("numpy", "nonzero", index::nonzero),
    ("numpy", "flatnonzero", index::flatnonzero),
    ("numpy", "count_nonzero", index::count_nonzero),
    ("numpy", "bincount", index::bincount),
    ("numpy", "histogram", index::histogram),
    ("numpy", "round", math_fn::round),
    ("numpy", "around", math_fn::round),
    ("numpy", "isposinf", math_fn::isposinf),
    ("numpy", "isneginf", math_fn::isneginf),
    ("numpy", "nan_to_num", math_fn::nan_to_num),
    ("numpy", "isclose", math_fn::isclose),
    ("numpy", "allclose", math_fn::allclose),
    ("numpy", "array_equal", math_fn::array_equal),
    ("numpy", "array_equiv", math_fn::array_equiv),
    ("numpy", "sinc", math_fn::sinc),
    ("numpy", "i0", math_fn::i0),
    ("numpy", "unwrap", math_fn::unwrap),
    ("numpy", "nansum", nan_fn::nansum),
    ("numpy", "nanprod", nan_fn::nanprod),
    ("numpy", "nanmin", nan_fn::nanmin),
    ("numpy", "nanmax", nan_fn::nanmax),
    ("numpy", "nanargmin", nan_fn::nanargmin),
    ("numpy", "nanargmax", nan_fn::nanargmax),
    ("numpy", "nanmean", nan_fn::nanmean),
    ("numpy", "nanvar", nan_fn::nanvar),
    ("numpy", "nanstd", nan_fn::nanstd),
    ("numpy", "nancumsum", nan_fn::nancumsum),
    ("numpy", "nancumprod", nan_fn::nancumprod),
    ("numpy", "nanmedian", nan_fn::nanmedian),
    ("numpy", "nanpercentile", nan_fn::nanpercentile),
    ("numpy", "nanquantile", nan_fn::nanquantile),
    ("numpy", "ptp", nan_fn::ptp),
    ("numpy", "average", nan_fn::average),
    ("numpy", "cumulative_sum", nan_fn::cumulative_sum),
    ("numpy", "cumulative_prod", nan_fn::cumulative_prod),
    ("numpy", "zeros", create_fn::zeros),
    ("numpy", "zeros_like", create_fn::zeros_like),
    ("numpy", "ones", create_fn::ones),
    ("numpy", "ones_like", create_fn::ones_like),
    ("numpy", "empty", create_fn::empty),
    ("numpy", "empty_like", create_fn::empty_like),
    ("numpy", "full", create_fn::full),
    ("numpy", "full_like", create_fn::full_like),
    ("numpy", "arange", create_fn::arange),
    ("numpy", "linspace", create_fn::linspace),
    ("numpy", "logspace", create_fn::logspace),
    ("numpy", "geomspace", create_fn::geomspace),
    ("numpy", "eye", create_fn::eye),
    ("numpy", "identity", create_fn::identity),
    ("numpy", "tri", create_fn::tri),
    ("numpy", "tril", create_fn::tril),
    ("numpy", "triu", create_fn::triu),
    ("numpy", "diag", create_fn::diag),
    ("numpy", "diagflat", create_fn::diagflat),
    ("numpy", "vander", create_fn::vander),
    ("numpy", "meshgrid", create_fn::meshgrid),
    ("numpy", "indices", create_fn::indices),
    ("numpy", "tril_indices", create_fn::tril_indices),
    ("numpy", "tril_indices_from", create_fn::tril_indices_from),
    ("numpy", "triu_indices", create_fn::triu_indices),
    ("numpy", "triu_indices_from", create_fn::triu_indices_from),
    ("numpy", "diag_indices", create_fn::diag_indices),
    ("numpy", "diag_indices_from", create_fn::diag_indices_from),
    ("numpy", "mask_indices", create_fn::mask_indices),
    ("numpy", "bartlett", create_fn::bartlett),
    ("numpy", "blackman", create_fn::blackman),
    ("numpy", "hamming", create_fn::hamming),
    ("numpy", "hanning", create_fn::hanning),
    ("numpy", "kaiser", create_fn::kaiser),
    ("numpy", "reshape", shape_fn::reshape),
    ("numpy", "ravel", shape_fn::ravel),
    ("numpy", "transpose", shape_fn::transpose),
    ("numpy", "permute_dims", shape_fn::permute_dims),
    ("numpy", "matrix_transpose", shape_fn::matrix_transpose),
    ("numpy", "swapaxes", shape_fn::swapaxes),
    ("numpy", "moveaxis", shape_fn::moveaxis),
    ("numpy", "rollaxis", shape_fn::rollaxis),
    ("numpy", "squeeze", shape_fn::squeeze),
    ("numpy", "expand_dims", shape_fn::expand_dims),
    ("numpy", "atleast_1d", shape_fn::atleast_1d),
    ("numpy", "atleast_2d", shape_fn::atleast_2d),
    ("numpy", "atleast_3d", shape_fn::atleast_3d),
    ("numpy", "broadcast_to", shape_fn::broadcast_to),
    ("numpy", "broadcast_arrays", shape_fn::broadcast_arrays),
    ("numpy", "broadcast_shapes", shape_fn::broadcast_shapes_py),
    ("numpy", "concatenate", shape_fn::concatenate),
    ("numpy", "concat", shape_fn::concat),
    ("numpy", "stack", shape_fn::stack_py),
    ("numpy", "vstack", shape_fn::vstack),
    ("numpy", "hstack", shape_fn::hstack),
    ("numpy", "dstack", shape_fn::dstack),
    ("numpy", "column_stack", shape_fn::column_stack),
    ("numpy", "block", shape_fn::block),
    ("numpy", "split", shape_fn::split),
    ("numpy", "array_split", shape_fn::array_split),
    ("numpy", "hsplit", shape_fn::hsplit),
    ("numpy", "vsplit", shape_fn::vsplit),
    ("numpy", "dsplit", shape_fn::dsplit),
    ("numpy", "unstack", shape_fn::unstack),
    ("numpy", "flip", shape_fn::flip),
    ("numpy", "fliplr", shape_fn::fliplr),
    ("numpy", "flipud", shape_fn::flipud),
    ("numpy", "rot90", shape_fn::rot90),
    ("numpy", "roll", shape_fn::roll),
    ("numpy", "repeat", shape_fn::repeat),
    ("numpy", "tile", shape_fn::tile),
    ("numpy", "ndim", shape_fn::ndim),
    ("numpy", "shape", shape_fn::shape_py),
    ("numpy", "size", shape_fn::size),
    ("numpy", "diff", extra_fn::diff),
    ("numpy", "ediff1d", extra_fn::ediff1d),
    ("numpy", "gradient", extra_fn::gradient),
    ("numpy", "trapezoid", extra_fn::trapezoid),
    ("numpy", "convolve", extra_fn::convolve),
    ("numpy", "correlate", extra_fn::correlate),
    ("numpy", "interp", extra_fn::interp),
    ("numpy", "cov", extra_fn::cov),
    ("numpy", "corrcoef", extra_fn::corrcoef),
    ("numpy", "digitize", extra_fn::digitize),
    (
        "numpy",
        "histogram_bin_edges",
        extra_fn::histogram_bin_edges,
    ),
    ("numpy", "histogram2d", extra_fn::histogram2d),
    ("numpy", "histogramdd", extra_fn::histogramdd),
    ("numpy", "lexsort", extra_fn::lexsort),
    ("numpy", "isin", extra_fn::isin),
    ("numpy", "intersect1d", extra_fn::intersect1d),
    ("numpy", "union1d", extra_fn::union1d),
    ("numpy", "setdiff1d", extra_fn::setdiff1d),
    ("numpy", "setxor1d", extra_fn::setxor1d),
    ("numpy", "unique_all", extra_fn::unique_all),
    ("numpy", "unique_counts", extra_fn::unique_counts),
    ("numpy", "unique_inverse", extra_fn::unique_inverse),
    ("numpy", "unique_values", extra_fn::unique_values),
    ("numpy", "pad", manip_fn::pad),
    ("numpy", "append", manip_fn::append),
    ("numpy", "insert", manip_fn::insert),
    ("numpy", "delete", manip_fn::delete),
    ("numpy", "resize", manip_fn::resize),
    ("numpy", "trim_zeros", manip_fn::trim_zeros),
    ("numpy", "copy", manip_fn::copy),
    ("numpy", "copyto", manip_fn::copyto),
    ("numpy", "fill_diagonal", manip_fn::fill_diagonal),
    ("numpy", "diagonal", manip_fn::diagonal),
    ("numpy", "trace", manip_fn::trace),
    ("numpy", "argwhere", manip_fn::argwhere),
    ("numpy", "extract", manip_fn::extract),
    ("numpy", "compress", manip_fn::compress),
    ("numpy", "choose", manip_fn::choose),
    ("numpy", "select", manip_fn::select),
    ("numpy", "piecewise", manip_fn::piecewise),
    ("numpy", "place", manip_fn::place),
    ("numpy", "put", manip_fn::put),
    ("numpy", "putmask", manip_fn::putmask),
    ("numpy", "put_along_axis", manip_fn::put_along_axis),
    ("numpy", "take_along_axis", manip_fn::take_along_axis),
    ("numpy", "ravel_multi_index", manip_fn::ravel_multi_index),
    ("numpy", "unravel_index", manip_fn::unravel_index),
    ("numpy", "ix_", manip_fn::ix_),
    ("numpy", "packbits", manip_fn::packbits),
    ("numpy", "unpackbits", manip_fn::unpackbits),
    ("numpy", "astype", manip_fn::astype),
    ("numpy", "ascontiguousarray", manip_fn::ascontiguousarray),
    ("numpy", "asfortranarray", manip_fn::asfortranarray),
    ("numpy", "asarray_chkfinite", manip_fn::asarray_chkfinite),
    ("numpy", "require", manip_fn::require),
    ("numpy", "array", manip_fn::array_fn),
    ("numpy", "asarray", manip_fn::asarray_fn),
    ("numpy", "asanyarray", manip_fn::asanyarray),
    ("numpy", "angle", complex_fn::angle),
    ("numpy", "imag", complex_fn::imag),
    ("numpy", "real", complex_fn::real),
    ("numpy", "real_if_close", complex_fn::real_if_close),
    ("numpy", "iscomplex", complex_fn::iscomplex),
    ("numpy", "iscomplexobj", complex_fn::iscomplexobj),
    ("numpy", "isreal", complex_fn::isreal),
    ("numpy", "isrealobj", complex_fn::isrealobj),
    ("numpy", "sort_complex", complex_fn::sort_complex),
    ("numpy.fft", "fft", fft_fn::fft),
    ("numpy.fft", "ifft", fft_fn::ifft),
    ("numpy.fft", "fft2", fft_fn::fft2),
    ("numpy.fft", "ifft2", fft_fn::ifft2),
    ("numpy.fft", "fftn", fft_fn::fftn),
    ("numpy.fft", "ifftn", fft_fn::ifftn),
    ("numpy.fft", "rfft", fft_fn::rfft),
    ("numpy.fft", "irfft", fft_fn::irfft),
    ("numpy.fft", "rfft2", fft_fn::rfft2),
    ("numpy.fft", "irfft2", fft_fn::irfft2),
    ("numpy.fft", "rfftn", fft_fn::rfftn),
    ("numpy.fft", "irfftn", fft_fn::irfftn),
    ("numpy.fft", "hfft", fft_fn::hfft),
    ("numpy.fft", "ihfft", fft_fn::ihfft),
    ("numpy.fft", "fftfreq", fft_fn::fftfreq),
    ("numpy.fft", "rfftfreq", fft_fn::rfftfreq),
    ("numpy.fft", "fftshift", fft_fn::fftshift),
    ("numpy.fft", "ifftshift", fft_fn::ifftshift),
    ("numpy.random", "default_rng", random_fn::default_rng),
];

/// Methods with the same parameters as the function, and `sort` and `partition`, which work in
/// place.
const METHODS: [(&CStr, Rust); 28] = [
    (c"sort", sort::sort),
    (c"argsort", sort::argsort),
    (c"partition", sort::partition),
    (c"argpartition", sort::argpartition),
    (c"cumsum", sort::cumsum),
    (c"cumprod", sort::cumprod),
    (c"searchsorted", sort::searchsorted),
    (c"take", index::take),
    (c"nonzero", index::nonzero),
    (c"round", math_fn::round),
    (c"reshape", shape_fn::reshape_method),
    (c"ravel", shape_fn::ravel),
    (c"flatten", shape_fn::flatten),
    (c"transpose", shape_fn::transpose_method),
    (c"swapaxes", shape_fn::swapaxes),
    (c"squeeze", shape_fn::squeeze),
    (c"repeat", shape_fn::repeat),
    (c"copy", manip_fn::ndarray_copy),
    (c"fill", manip_fn::ndarray_fill),
    (c"diagonal", manip_fn::diagonal),
    (c"trace", manip_fn::trace),
    (c"compress", manip_fn::ndarray_compress),
    (c"choose", manip_fn::ndarray_choose),
    (c"put", manip_fn::ndarray_put),
    (c"astype", manip_fn::ndarray_astype),
    (c"conj", complex_fn::ndarray_conj),
    (c"conjugate", complex_fn::ndarray_conj),
    (c"clip", |py, t, args, named| unsafe {
        let [a, min, max, out] = arguments([c"self", c"min", c"max", c"out"], 4, args, named)?;
        if a.is_null() {
            return None;
        }
        select::clip_fn(py, t, a, min, max, out)
    }),
];

/// The methods of `numpy.ndarray` that `METHODS` replaces.
pub type Replaced = [*mut PyObject; METHODS.len()];

unsafe extern "C" fn method<const M: usize>(
    this: *mut PyObject,
    args: *const *mut PyObject,
    nargs: ffi::Py_ssize_t,
    names: *mut PyObject,
) -> *mut PyObject {
    // SAFETY: Python calls methods while attached, `args` holds `nargs` positional arguments and
    // then one for each of the `names`.
    unsafe {
        let py = Python::assume_attached();
        let t = types(py);
        let mut all = vec![this];
        all.extend((0..nargs).map(|i| *args.offset(i)));
        let count = match names.is_null() {
            true => 0,
            false => ffi::PyTuple_Size(names),
        };
        let named: Vec<_> = (0..count)
            .map(|i| (ffi::PyTuple_GetItem(names, i), *args.offset(nargs + i)))
            .collect();
        match METHODS[M].1(py, t, &all, &named) {
            Some(result) => result,
            None => via_method(py, t, t.others[M], this, args, nargs, names),
        }
    }
}

/// The unbound methods of `numpy.ndarray`, and ours to put in their place.
pub fn methods(ndarray: &Bound<'_, PyAny>) -> PyResult<(Replaced, Vec<ffi::PyMethodDef>)> {
    let functions: [ffi::PyCFunctionFastWithKeywords; METHODS.len()] = [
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
    ];
    let mut base = [null_mut(); METHODS.len()];
    let mut ours = Vec::new();
    for (i, (name, _)) in METHODS.iter().enumerate() {
        let (method, def) = replace(ndarray, name, functions[i])?;
        base[i] = method;
        ours.push(def);
    }
    Ok((base, ours))
}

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
        if t.native {
            // Rust reads numers arrays as they are. NumPy gets its views of them, and the caller
            // gets numers arrays back, and what was given as `out=` as itself.
            let mut seen = Vec::new();
            if let Some(out) = kwargs.map(|k| k.get_item("out")).transpose()?.flatten() {
                keep_out(&out, &mut seen);
            }
            if let Some(result) = self.run(args, kwargs) {
                let result = result?;
                if seen.is_empty()
                    && (result.is_instance_of::<crate::native::NativeArray>()
                        || result.is_none()
                        || result.is_exact_instance_of::<pyo3::types::PyBool>()
                        || result.is_exact_instance_of::<pyo3::types::PyInt>()
                        || result.is_exact_instance_of::<pyo3::types::PyFloat>()
                        || result.is_exact_instance_of::<pyo3::types::PyComplex>())
                {
                    return Ok(result);
                }
                for x in args
                    .iter()
                    .chain(kwargs.into_iter().flat_map(|k| k.values()))
                {
                    keep_view(&x, &mut seen);
                }
                return from_numpy(py, &result, &seen);
            }
            let args = to_numpy(py, args.as_any(), &mut seen)?.cast_into::<PyTuple>()?;
            let kwargs = match kwargs {
                Some(k) => Some(to_numpy(py, k.as_any(), &mut seen)?.cast_into::<PyDict>()?),
                None => None,
            };
            let result = self.func.bind(py).call(&args, kwargs.as_ref())?;
            return from_numpy(py, &result, &seen);
        }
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
        let kwargs: Vec<_> = kwargs.into_iter().flatten().collect();
        let named: Vec<_> = kwargs
            .iter()
            .map(|(k, v)| (k.as_ptr(), v.as_ptr()))
            .collect();
        // SAFETY: `args` holds valid objects; a non-null result is a reference we own.
        unsafe {
            let result = rust(py, types(py), &args, &named)?;
            Some(Bound::from_owned_ptr_or_err(py, result))
        }
    }
}
