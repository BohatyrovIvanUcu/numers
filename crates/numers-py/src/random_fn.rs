//! Python bindings for modern NumPy RNG: `SeedSequence`, `PCG64`, `Generator` (44 methods),
//! and `numpy.random.default_rng`.

use std::ffi::c_int;
use std::ptr::null_mut;
use std::sync::{Arc, Mutex};

use numers::raw::{RawBool, broadcast_shape, broadcast_strides};
use numers::ufunc::assign;
use numers::{
    Array, DType, DynArray, Generator, Item, MAX_NDIM, MvNormMethod, Pcg64, SeedSequence,
    broadcast_shapes, index_dyn, random_dyn,
};
use numpy::npyffi::PY_ARRAY_API;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::ffi::{self, PyObject};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList, PyTuple};

use crate::array::{Types, types};
use crate::bridge::{operand, to_python, type_num};
use crate::create_fn::parse_dtype;
use crate::function::{Named, arguments};
use crate::operand::Kind;
use crate::sort::{position, target};
use crate::ufunc::new_array;

type Output = Option<*mut PyObject>;

fn map_err(e: numers::Error) -> PyErr {
    match e {
        numers::Error::InvalidValue => PyValueError::new_err("invalid distribution parameter"),
        numers::Error::ShapeMismatch => PyValueError::new_err("shape mismatch"),
        _ => PyValueError::new_err("random sampling failed"),
    }
}

/// Extracts little-endian 32-bit unsigned words from a non-negative Python `int`.
fn pyint_to_u32_words(obj: &Bound<'_, PyAny>) -> PyResult<Vec<u32>> {
    if obj.is_instance_of::<pyo3::types::PyBool>() {
        return Err(PyTypeError::new_err("bool cannot be used as seed integer"));
    }
    if !obj.ge(0)? {
        return Err(PyValueError::new_err(
            "SeedSequence entropy must be non-negative",
        ));
    }
    let bit_len: usize = obj.call_method0("bit_length")?.extract()?;
    if bit_len == 0 {
        return Ok(vec![0]);
    }
    let n_words = bit_len.div_ceil(32);
    let n_bytes = n_words * 4;
    let b = obj.call_method1("to_bytes", (n_bytes, "little"))?;
    let raw = b.cast::<PyBytes>()?.as_bytes();
    Ok(raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect())
}

fn parse_seed_words(obj: &Bound<'_, PyAny>) -> PyResult<Option<Vec<u32>>> {
    if obj.is_none() {
        return Ok(None);
    }
    if obj.is_instance_of::<pyo3::types::PyInt>() {
        return Ok(Some(pyint_to_u32_words(obj)?));
    }
    if let Ok(seq) = obj.extract::<Vec<Bound<'_, PyAny>>>() {
        let mut words = Vec::new();
        for item in seq {
            if let Some(sub) = parse_seed_words(&item)? {
                words.extend(sub);
            }
        }
        return Ok(Some(words));
    }
    Err(PyTypeError::new_err("unsupported seed type"))
}

fn parse_size(size: Option<&Bound<'_, PyAny>>) -> PyResult<Option<Vec<usize>>> {
    let Some(s) = size else {
        return Ok(None);
    };
    if s.is_none() {
        return Ok(None);
    }
    if let Ok(n) = s.extract::<isize>() {
        if n < 0 {
            return Err(PyValueError::new_err("negative dimensions are not allowed"));
        }
        return Ok(Some(vec![n as usize]));
    }
    if let Ok(dims) = s.extract::<Vec<isize>>() {
        if dims.len() > MAX_NDIM {
            return Err(PyValueError::new_err("dimensions exceed MAX_NDIM"));
        }
        let mut out = Vec::with_capacity(dims.len());
        for d in dims {
            if d < 0 {
                return Err(PyValueError::new_err("negative dimensions are not allowed"));
            }
            out.push(d as usize);
        }
        return Ok(Some(out));
    }
    Err(PyTypeError::new_err("invalid size argument"))
}

/// The array in `obj` for the core, with NumPy's type number of its elements: numers' own
/// arrays and NumPy's as they are, anything else (a list) as NumPy makes an array of it.
fn input_array(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<(DynArray, c_int)> {
    if let Some(found) = operand(obj) {
        return Ok(found);
    }
    let made = ensure_array(py, obj)?;
    operand(&made).ok_or_else(|| PyTypeError::new_err("unsupported array"))
}

/// The array `out`, which a method fills.
fn out_array(out: &Bound<'_, PyAny>) -> PyResult<DynArray> {
    operand(out)
        .map(|(a, _)| a)
        .ok_or_else(|| PyTypeError::new_err("out must be ndarray/Array"))
}

/// The shape of the samples: `size`, or else that of `out`.
fn sample_shape(
    size: Option<&Bound<'_, PyAny>>,
    out: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<Vec<usize>>> {
    Ok(match (parse_size(size)?, out) {
        (Some(s), _) => Some(s),
        (None, Some(o)) => Some(out_array(o)?.shape().to_vec()),
        (None, None) => None,
    })
}

/// Fills `out`, of float32 (`is_f32`) or float64, with `data` of `shape`; gives `out` back.
fn fill_out<'py>(
    out: &Bound<'py, PyAny>,
    data: &[f64],
    shape: &[usize],
    is_f32: bool,
) -> PyResult<Py<PyAny>> {
    let dst = out_array(out)?;
    if dst.dtype() != if is_f32 { DType::F32 } else { DType::F64 } {
        return Err(PyTypeError::new_err("out dtype mismatch"));
    }
    if dst.shape() != shape {
        return Err(PyValueError::new_err("out shape mismatch"));
    }
    if !dst.is_writeable() {
        return Err(PyValueError::new_err("out array is not writeable"));
    }
    let src = DynArray::from_vec(data.to_vec(), shape).map_err(map_err)?;
    assign(&dst, &src).map_err(map_err)?;
    Ok(out.clone().unbind())
}

/// A new array for Python: numers' own in native mode, else a `numers.ndarray`, or a plain 0-d
/// `numpy.ndarray` for `shape == ()`. With `scalar`, NumPy's scalar instead of a 0-d array.
fn emit_array(py: Python<'_>, a: DynArray, num: c_int, scalar: bool) -> PyResult<Py<PyAny>> {
    let t = types(py);
    if t.native {
        return Ok(to_python(py, a, Some(num), scalar)?.unbind());
    }
    let a = a.copy(numers::Order::C);
    // SAFETY: attached; `obj` is a new C-contiguous array of `a`'s shape and type.
    unsafe {
        let obj = alloc_nd_or_0d(py, t, num, a.shape())?;
        if !a.is_empty() {
            let bytes = a.len() * a.dtype().size();
            target::<u8>(obj)
                .0
                .copy_from_nonoverlapping(a.as_ptr(), bytes);
        }
        let obj = if scalar && a.ndim() == 0 {
            crate::native::array_return(py, obj)
        } else {
            obj
        };
        Bound::from_owned_ptr_or_err(py, obj).map(Bound::unbind)
    }
}

/// `data` with `shape` as a new array for Python, of NumPy's usual type for `T`.
fn emit_vec<T: Item>(py: Python<'_>, data: Vec<T>, shape: &[usize]) -> PyResult<Py<PyAny>> {
    let num = type_num(T::DTYPE).expect("a number type");
    emit_array(
        py,
        DynArray::from_vec(data, shape).map_err(map_err)?,
        num,
        false,
    )
}

/// The samples for Python: a float for no shape, else an array of float32 (`is_f32`) or float64,
/// or `out` filled.
fn emit_f64<'py>(
    py: Python<'py>,
    data: &[f64],
    shape: Option<&[usize]>,
    is_f32: bool,
    out: Option<&Bound<'py, PyAny>>,
) -> PyResult<Py<PyAny>> {
    if let Some(out_obj) = out {
        let target_shape = shape.ok_or_else(|| PyValueError::new_err("out requires shape"))?;
        return fill_out(out_obj, data, target_shape, is_f32);
    }
    let Some(sh) = shape else {
        return Ok(data[0].into_pyobject(py)?.into_any().unbind());
    };
    if is_f32 {
        emit_vec(py, data.iter().map(|&v| v as f32).collect(), sh)
    } else {
        emit_vec(py, data.to_vec(), sh)
    }
}

fn emit_f32<'py>(
    py: Python<'py>,
    data: &[f32],
    shape: Option<&[usize]>,
    out: Option<&Bound<'py, PyAny>>,
) -> PyResult<Py<PyAny>> {
    if let (None, Some(sh)) = (out, shape) {
        return emit_vec(py, data.to_vec(), sh);
    }
    let wide: Vec<f64> = data.iter().map(|&v| f64::from(v)).collect();
    emit_f64(py, &wide, shape, true, out)
}

fn emit_i64<'py>(py: Python<'py>, data: &[i64], shape: Option<&[usize]>) -> PyResult<Py<PyAny>> {
    let Some(sh) = shape else {
        return Ok(data[0].into_pyobject(py)?.into_any().unbind());
    };
    emit_vec(py, data.to_vec(), sh)
}

unsafe fn alloc_nd_or_0d(
    py: Python<'_>,
    t: &Types,
    type_num: c_int,
    shape: &[usize],
) -> PyResult<*mut PyObject> {
    unsafe {
        let obj = if shape.is_empty() {
            PY_ARRAY_API.PyArray_NewFromDescr(
                py,
                t.ndarray,
                PY_ARRAY_API.PyArray_DescrFromType(py, type_num),
                0,
                null_mut(),
                null_mut(),
                null_mut(),
                0,
                null_mut(),
            )
        } else {
            new_array(py, t, type_num, shape, 0)
        };
        if obj.is_null() {
            Err(PyErr::fetch(py))
        } else {
            Ok(obj)
        }
    }
}

fn c_elem_strides(shape: &[usize]) -> Vec<isize> {
    let mut s = vec![0isize; shape.len()];
    let mut step = 1isize;
    for i in (0..shape.len()).rev() {
        s[i] = step;
        step *= shape[i] as isize;
    }
    s
}

fn parse_float_dtype(py: Python<'_>, dtype: Option<&Bound<'_, PyAny>>) -> PyResult<bool> {
    let Some(dt) = dtype else {
        return Ok(false);
    };
    if dt.is_none() {
        return Ok(false);
    }
    let (k, _) = unsafe { parse_dtype(py, dt.as_ptr(), (Kind::F64, Kind::F64.type_num())) }
        .ok_or_else(|| PyTypeError::new_err("only float32 and float64 are supported"))?;
    match k {
        Kind::F64 => Ok(false),
        Kind::F32 => Ok(true),
        _ => Err(PyTypeError::new_err(
            "only float32 and float64 are supported",
        )),
    }
}

fn coerce_f64_param(
    py: Python<'_>,
    obj: &Bound<'_, PyAny>,
) -> PyResult<(Vec<f64>, Vec<usize>, bool)> {
    if let Ok(v) = obj.extract::<f64>() {
        return Ok((vec![v], vec![], true));
    }
    let (a, _) = input_array(py, obj)
        .map_err(|_| PyTypeError::new_err("expected float or numeric array"))?;
    let data = a
        .astype(DType::F64)
        .ok()
        .and_then(|f| f.to_vec::<f64>())
        .ok_or_else(|| PyTypeError::new_err("unsupported dtype"))?;
    let shape = a.shape().to_vec();
    let is_empty = shape.is_empty();
    Ok((data, shape, is_empty))
}

fn coerce_i64_param(
    py: Python<'_>,
    obj: &Bound<'_, PyAny>,
) -> PyResult<(Vec<i64>, Vec<usize>, bool)> {
    if !obj.is_instance_of::<pyo3::types::PyBool>()
        && let Ok(v) = obj.extract::<i64>()
    {
        return Ok((vec![v], vec![], true));
    }
    let (fvals, shape, is_sc) = coerce_f64_param(py, obj)?;
    Ok((fvals.into_iter().map(|x| x as i64).collect(), shape, is_sc))
}

fn broadcast_param_coords(
    src_data: &[f64],
    src_shape: &[usize],
    target_shape: &[usize],
) -> PyResult<Vec<f64>> {
    if src_shape == target_shape {
        return Ok(src_data.to_vec());
    }
    if src_shape.is_empty() {
        let total: usize = target_shape.iter().product::<usize>().max(1);
        return Ok(vec![src_data[0]; total]);
    }
    let ces = c_elem_strides(src_shape);
    let bst = broadcast_strides(src_shape, &ces, target_shape).map_err(map_err)?;
    let total: usize = target_shape.iter().product::<usize>().max(1);
    if target_shape.contains(&0) {
        return Ok(Vec::new());
    }
    let mut out = vec![0.0f64; total];
    let mut coord = vec![0usize; target_shape.len()];
    for slot in &mut out {
        let mut off = 0isize;
        for d in 0..target_shape.len() {
            off += coord[d] as isize * bst[d];
        }
        *slot = src_data[off as usize];
        for d in (0..target_shape.len()).rev() {
            coord[d] += 1;
            if coord[d] < target_shape[d] {
                break;
            }
            coord[d] = 0;
        }
    }
    Ok(out)
}

fn broadcast_i64_coords(
    src_data: &[i64],
    src_shape: &[usize],
    target_shape: &[usize],
) -> PyResult<Vec<i64>> {
    if src_shape.is_empty() {
        let total: usize = target_shape.iter().product::<usize>().max(1);
        return Ok(vec![src_data[0]; total]);
    }
    let ces = c_elem_strides(src_shape);
    let bst = broadcast_strides(src_shape, &ces, target_shape).map_err(map_err)?;
    let total: usize = target_shape.iter().product::<usize>().max(1);
    if target_shape.contains(&0) {
        return Ok(Vec::new());
    }
    let mut out = vec![0i64; total];
    let mut coord = vec![0usize; target_shape.len()];
    for slot in &mut out {
        let mut off = 0isize;
        for d in 0..target_shape.len() {
            off += coord[d] as isize * bst[d];
        }
        *slot = src_data[off as usize];
        for d in (0..target_shape.len()).rev() {
            coord[d] += 1;
            if coord[d] < target_shape[d] {
                break;
            }
            coord[d] = 0;
        }
    }
    Ok(out)
}

fn resolve_sample_shape(
    param_shapes: &[&[usize]],
    size: Option<&Bound<'_, PyAny>>,
    all_scalar: bool,
) -> PyResult<Option<Vec<usize>>> {
    let req = parse_size(size)?;
    if let Some(sh) = req {
        for psh in param_shapes {
            if !psh.is_empty() {
                let tail_start = sh.len().checked_sub(psh.len()).ok_or_else(|| {
                    PyValueError::new_err("size is not compatible with parameter shape")
                })?;
                broadcast_shape(&sh[tail_start..], psh).map_err(map_err)?;
                // Verify exact broadcast to suffix or full shape:
                if sh[tail_start..] != **psh
                    && sh[tail_start..]
                        .iter()
                        .zip(psh.iter())
                        .any(|(&a, &b)| b != 1 && a != b)
                {
                    return Err(PyValueError::new_err(
                        "size incompatible with parameter shape",
                    ));
                }
            }
        }
        return Ok(Some(sh));
    }
    if all_scalar {
        return Ok(None);
    }
    Ok(Some(broadcast_shapes(param_shapes).map_err(map_err)?))
}

fn sample_1_f64<'py>(
    rng: &Arc<Mutex<Generator>>,
    py: Python<'py>,
    p1: &Bound<'py, PyAny>,
    size: Option<&Bound<'py, PyAny>>,
    mut draw: impl FnMut(&mut Generator, f64) -> numers::Result<f64>,
) -> PyResult<Py<PyAny>> {
    let (v1, s1, sc1) = coerce_f64_param(py, p1)?;
    let sh = resolve_sample_shape(&[&s1], size, sc1)?;
    let target = sh.as_deref().unwrap_or(&[]);
    let b1 = broadcast_param_coords(&v1, &s1, target)?;
    let n: usize = target
        .iter()
        .product::<usize>()
        .max(usize::from(sh.is_none()));
    let mut out = Vec::with_capacity(n);
    if !target.contains(&0) {
        let mut guard = rng.lock().unwrap();
        for &a in b1.iter().take(n) {
            out.push(draw(&mut guard, a).map_err(map_err)?);
        }
    }
    emit_f64(py, &out, sh.as_deref(), false, None)
}

fn sample_2_f64<'py>(
    rng: &Arc<Mutex<Generator>>,
    py: Python<'py>,
    p1: &Bound<'py, PyAny>,
    p2: &Bound<'py, PyAny>,
    size: Option<&Bound<'py, PyAny>>,
    mut draw: impl FnMut(&mut Generator, f64, f64) -> numers::Result<f64>,
) -> PyResult<Py<PyAny>> {
    let (v1, s1, sc1) = coerce_f64_param(py, p1)?;
    let (v2, s2, sc2) = coerce_f64_param(py, p2)?;
    let sh = resolve_sample_shape(&[&s1, &s2], size, sc1 && sc2)?;
    let target = sh.as_deref().unwrap_or(&[]);
    let b1 = broadcast_param_coords(&v1, &s1, target)?;
    let b2 = broadcast_param_coords(&v2, &s2, target)?;
    let n: usize = target
        .iter()
        .product::<usize>()
        .max(usize::from(sh.is_none()));
    let mut out = Vec::with_capacity(n);
    if !target.contains(&0) {
        let mut guard = rng.lock().unwrap();
        for (&a, &b) in b1.iter().zip(&b2).take(n) {
            out.push(draw(&mut guard, a, b).map_err(map_err)?);
        }
    }
    emit_f64(py, &out, sh.as_deref(), false, None)
}

fn sample_3_f64<'py>(
    rng: &Arc<Mutex<Generator>>,
    py: Python<'py>,
    p1: &Bound<'py, PyAny>,
    p2: &Bound<'py, PyAny>,
    p3: &Bound<'py, PyAny>,
    size: Option<&Bound<'py, PyAny>>,
    mut draw: impl FnMut(&mut Generator, f64, f64, f64) -> numers::Result<f64>,
) -> PyResult<Py<PyAny>> {
    let (v1, s1, sc1) = coerce_f64_param(py, p1)?;
    let (v2, s2, sc2) = coerce_f64_param(py, p2)?;
    let (v3, s3, sc3) = coerce_f64_param(py, p3)?;
    let sh = resolve_sample_shape(&[&s1, &s2, &s3], size, sc1 && sc2 && sc3)?;
    let target = sh.as_deref().unwrap_or(&[]);
    let b1 = broadcast_param_coords(&v1, &s1, target)?;
    let b2 = broadcast_param_coords(&v2, &s2, target)?;
    let b3 = broadcast_param_coords(&v3, &s3, target)?;
    let n: usize = target
        .iter()
        .product::<usize>()
        .max(usize::from(sh.is_none()));
    let mut out = Vec::with_capacity(n);
    if !target.contains(&0) {
        let mut guard = rng.lock().unwrap();
        for i in 0..n {
            out.push(draw(&mut guard, b1[i], b2[i], b3[i]).map_err(map_err)?);
        }
    }
    emit_f64(py, &out, sh.as_deref(), false, None)
}

fn sample_1_f64_to_i64<'py>(
    rng: &Arc<Mutex<Generator>>,
    py: Python<'py>,
    p1: &Bound<'py, PyAny>,
    size: Option<&Bound<'py, PyAny>>,
    mut draw: impl FnMut(&mut Generator, f64) -> numers::Result<i64>,
) -> PyResult<Py<PyAny>> {
    let (v1, s1, sc1) = coerce_f64_param(py, p1)?;
    let sh = resolve_sample_shape(&[&s1], size, sc1)?;
    let target = sh.as_deref().unwrap_or(&[]);
    let b1 = broadcast_param_coords(&v1, &s1, target)?;
    let n: usize = target
        .iter()
        .product::<usize>()
        .max(usize::from(sh.is_none()));
    let mut out = Vec::with_capacity(n);
    if !target.contains(&0) {
        let mut guard = rng.lock().unwrap();
        for &a in b1.iter().take(n) {
            out.push(draw(&mut guard, a).map_err(map_err)?);
        }
    }
    emit_i64(py, &out, sh.as_deref())
}

// =========================================================================
// PyClasses: SeedSequence, PCG64, Generator
// =========================================================================

#[pyclass(name = "SeedSequence", module = "numers")]
#[derive(Clone)]
pub struct PySeedSequence {
    inner: SeedSequence,
}

#[pymethods]
impl PySeedSequence {
    #[new]
    #[pyo3(signature = (entropy=None, *, spawn_key=None, pool_size=4))]
    fn new(
        entropy: Option<&Bound<'_, PyAny>>,
        spawn_key: Option<Vec<u32>>,
        pool_size: usize,
    ) -> PyResult<Self> {
        let words = match entropy {
            None => None,
            Some(e) => parse_seed_words(e)?,
        };
        Ok(Self {
            inner: SeedSequence::from_words(words, spawn_key.unwrap_or_default(), pool_size),
        })
    }

    #[getter]
    fn pool<'py>(&self, py: Python<'py>) -> PyResult<Py<PyAny>> {
        emit_vec(py, self.inner.pool.to_vec(), &[self.inner.pool.len()])
    }

    #[getter]
    fn spawn_key<'py>(&self, py: Python<'py>) -> PyResult<Py<PyTuple>> {
        Ok(PyTuple::new(py, &self.inner.spawn_key)?.unbind())
    }

    #[getter]
    fn n_children_spawned(&self) -> u32 {
        self.inner.n_children_spawned
    }

    #[pyo3(signature = (n_words, dtype=None))]
    fn generate_state<'py>(
        &self,
        py: Python<'py>,
        n_words: usize,
        dtype: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let is_u64 = match dtype {
            None => false,
            Some(d) => {
                let (k, _) =
                    unsafe { parse_dtype(py, d.as_ptr(), (Kind::U32, Kind::U32.type_num())) }
                        .ok_or_else(|| PyTypeError::new_err("unsupported dtype"))?;
                matches!(k, Kind::U64 | Kind::I64)
            }
        };
        if is_u64 {
            emit_vec(py, self.inner.generate_state_u64(n_words), &[n_words])
        } else {
            emit_vec(py, self.inner.generate_state_u32(n_words), &[n_words])
        }
    }

    #[pyo3(signature = (n_children=1))]
    fn spawn(&mut self, n_children: usize) -> Vec<PySeedSequence> {
        self.inner
            .spawn(n_children)
            .into_iter()
            .map(|ss| PySeedSequence { inner: ss })
            .collect()
    }
}

#[pyclass(name = "PCG64", module = "numers")]
#[derive(Clone)]
pub struct PyPcg64 {
    inner: Arc<Mutex<Generator>>,
}

#[pymethods]
impl PyPcg64 {
    #[new]
    #[pyo3(signature = (seed=None))]
    fn new(seed: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        let ss = match seed {
            None => SeedSequence::from_words(None, Vec::new(), 4),
            Some(s) if s.is_instance_of::<PySeedSequence>() => {
                s.extract::<PyRef<'_, PySeedSequence>>()?.inner.clone()
            }
            Some(s) => SeedSequence::from_words(parse_seed_words(s)?, Vec::new(), 4),
        };
        let engine = Generator::from_pcg64(Pcg64::from_seed_sequence(ss));
        Ok(Self {
            inner: Arc::new(Mutex::new(engine)),
        })
    }

    #[getter]
    fn state<'py>(&self, py: Python<'py>) -> PyResult<Py<PyAny>> {
        let guard = self.inner.lock().unwrap();
        let st_dict = PyDict::new(py);
        st_dict.set_item("state", guard.rng.state)?;
        st_dict.set_item("inc", guard.rng.inc)?;
        let out = PyDict::new(py);
        out.set_item("bit_generator", "PCG64")?;
        out.set_item("state", st_dict)?;
        out.set_item("has_uint32", u32::from(guard.rng.has_uint32))?;
        out.set_item("uinteger", guard.rng.uinteger)?;
        Ok(out.into_any().unbind())
    }

    #[getter]
    fn seed_seq(&self) -> PySeedSequence {
        let guard = self.inner.lock().unwrap();
        PySeedSequence {
            inner: guard.rng.seed_seq.clone(),
        }
    }

    #[pyo3(signature = (size=None, output=true))]
    fn random_raw<'py>(
        &self,
        py: Python<'py>,
        size: Option<&Bound<'py, PyAny>>,
        output: bool,
    ) -> PyResult<Py<PyAny>> {
        let sh = parse_size(size)?;
        let n = sh.as_ref().map_or(1, |s| s.iter().product::<usize>());
        let vals: Vec<u64> = {
            let mut guard = self.inner.lock().unwrap();
            (0..n).map(|_| guard.rng.next_u64()).collect()
        };
        if !output {
            return Ok(py.None());
        }
        let Some(ref shape) = sh else {
            return Ok(vals[0].into_pyobject(py)?.into_any().unbind());
        };
        emit_vec(py, vals, shape)
    }

    fn advance(&self, delta: u128) -> PyPcg64 {
        self.inner.lock().unwrap().rng.advance(delta);
        self.clone()
    }
}

#[pyclass(name = "Generator", module = "numers")]
#[derive(Clone)]
pub struct PyGenerator {
    inner: Arc<Mutex<Generator>>,
}

#[pymethods]
impl PyGenerator {
    #[new]
    fn new(bit_generator: PyRef<'_, PyPcg64>) -> Self {
        Self {
            inner: bit_generator.inner.clone(),
        }
    }

    #[staticmethod]
    fn _from_pcg64_state(state: u128, inc: u128, has_uint32: bool, uinteger: u32) -> Self {
        let mut g = Generator::from_u64(0);
        g.rng.state = state;
        g.rng.inc = inc;
        g.rng.has_uint32 = has_uint32;
        g.rng.uinteger = uinteger;
        Self {
            inner: Arc::new(Mutex::new(g)),
        }
    }

    fn _set_pcg64_state(&self, state: u128, inc: u128, has_uint32: bool, uinteger: u32) {
        let mut g = self.inner.lock().unwrap();
        g.rng.state = state;
        g.rng.inc = inc;
        g.rng.has_uint32 = has_uint32;
        g.rng.uinteger = uinteger;
    }

    #[getter]
    fn bit_generator(&self) -> PyPcg64 {
        PyPcg64 {
            inner: self.inner.clone(),
        }
    }

    // ---------------------------------------------------------------------
    // Core / Permutations / Spawn (8 methods)
    // ---------------------------------------------------------------------

    fn spawn(&self, n_children: usize) -> Vec<PyGenerator> {
        let children = self.inner.lock().unwrap().spawn(n_children);
        children
            .into_iter()
            .map(|g| PyGenerator {
                inner: Arc::new(Mutex::new(g)),
            })
            .collect()
    }

    fn bytes<'py>(&self, py: Python<'py>, length: usize) -> Py<PyBytes> {
        let buf = self.inner.lock().unwrap().bytes(length);
        PyBytes::new(py, &buf).unbind()
    }

    #[pyo3(signature = (low, high=None, size=None, dtype=None, endpoint=false))]
    fn integers<'py>(
        &self,
        py: Python<'py>,
        low: &Bound<'py, PyAny>,
        high: Option<&Bound<'py, PyAny>>,
        size: Option<&Bound<'py, PyAny>>,
        dtype: Option<&Bound<'py, PyAny>>,
        endpoint: bool,
    ) -> PyResult<Py<PyAny>> {
        let (kind, type_num) = match dtype {
            None => (Kind::I64, Kind::I64.type_num()),
            Some(dt) => unsafe { parse_dtype(py, dt.as_ptr(), (Kind::I64, Kind::I64.type_num())) }
                .ok_or_else(|| PyTypeError::new_err("unsupported dtype for integers"))?,
        };
        if kind.is_float() {
            return Err(PyTypeError::new_err("Unsupported dtype for integers"));
        }
        let (v_lo, s_lo, sc_lo, v_hi, s_hi, sc_hi) = match high.filter(|h| !h.is_none()) {
            None => {
                let (h, sh, sch) = coerce_i64_param(py, low)?;
                let len = h.len();
                (vec![0i64; len], sh.clone(), sch, h, sh, sch)
            }
            Some(hi_obj) => {
                let (lo, sl, scl) = coerce_i64_param(py, low)?;
                let (hi, sh, sch) = coerce_i64_param(py, hi_obj)?;
                (lo, sl, scl, hi, sh, sch)
            }
        };
        let sh = resolve_sample_shape(&[&s_lo, &s_hi], size, sc_lo && sc_hi)?;
        let target_shape = sh.as_deref().unwrap_or(&[]);
        let blo = broadcast_i64_coords(&v_lo, &s_lo, target_shape)?;
        let bhi = broadcast_i64_coords(&v_hi, &s_hi, target_shape)?;
        let n: usize = target_shape
            .iter()
            .product::<usize>()
            .max(usize::from(sh.is_none()));

        let mut raw_i64 = Vec::with_capacity(n);
        let mut raw_u64 = Vec::with_capacity(if kind == Kind::U64 { n } else { 0 });
        if !target_shape.contains(&0) {
            let mut guard = self.inner.lock().unwrap();
            let mut bits = random_dyn::BitBuffer::default();
            for (&lo, &hi) in blo.iter().zip(&bhi).take(n) {
                match kind {
                    Kind::Bool => {
                        let (l, h) = (lo, hi);
                        if l < 0
                            || h > 1 + i64::from(!endpoint)
                            || (endpoint && l > h)
                            || (!endpoint && l >= h)
                        {
                            return Err(PyValueError::new_err("low >= high"));
                        }
                        let v = if (endpoint && l == h) || (!endpoint && l + 1 == h) {
                            l
                        } else {
                            i64::from(guard.rng.buffered_bool(&mut bits))
                        };
                        raw_i64.push(v);
                    }
                    Kind::I8 | Kind::U8 => {
                        let span = check_int_bounds(lo, hi, endpoint)?;
                        if span <= u8::MAX as u64 {
                            let off = guard.rng.buffered_bounded(span as u32, 8, &mut bits);
                            raw_i64.push(lo.wrapping_add_unsigned(off as u64));
                        } else {
                            return Err(PyValueError::new_err("out of bounds"));
                        }
                    }
                    Kind::I16 | Kind::U16 => {
                        let span = check_int_bounds(lo, hi, endpoint)?;
                        if span <= u16::MAX as u64 {
                            let off = guard.rng.buffered_bounded(span as u32, 16, &mut bits);
                            raw_i64.push(lo.wrapping_add_unsigned(off as u64));
                        } else {
                            return Err(PyValueError::new_err("out of bounds"));
                        }
                    }
                    Kind::U64 => {
                        let span = check_int_bounds(lo, hi, endpoint)?;
                        raw_u64.push((lo as u64).wrapping_add(guard.rng.bounded_u64(span)));
                    }
                    _ => {
                        raw_i64.push(guard.integers_i64(lo, hi, endpoint).map_err(map_err)?);
                    }
                }
            }
        }
        let Some(out_shape) = sh else {
            return match kind {
                Kind::Bool => Ok((raw_i64[0] != 0)
                    .into_pyobject(py)?
                    .to_owned()
                    .into_any()
                    .unbind()),
                Kind::U64 => Ok(raw_u64[0].into_pyobject(py)?.into_any().unbind()),
                _ => Ok(raw_i64[0].into_pyobject(py)?.into_any().unbind()),
            };
        };
        let a = match kind {
            Kind::Bool => {
                let bools = raw_i64.iter().map(|&v| RawBool::from(v != 0)).collect();
                DynArray::from_vec::<RawBool>(bools, &out_shape)
            }
            Kind::U64 => DynArray::from_vec(raw_u64, &out_shape),
            // The bounds checks above keep each value in range: `as` only narrows the type.
            _ => DynArray::from_vec(raw_i64, &out_shape).and_then(|a| a.astype(dtype_of(kind))),
        }
        .map_err(map_err)?;
        emit_array(py, a, type_num, false)
    }

    #[pyo3(signature = (size=None, dtype=None, out=None))]
    fn random<'py>(
        &self,
        py: Python<'py>,
        size: Option<&Bound<'py, PyAny>>,
        dtype: Option<&Bound<'py, PyAny>>,
        out: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let is_f32 = parse_float_dtype(py, dtype)?;
        let sh = sample_shape(size, out)?;
        let n = sh.as_ref().map_or(1, |s| s.iter().product::<usize>());
        if is_f32 {
            let mut vals = Vec::with_capacity(n);
            {
                let mut guard = self.inner.lock().unwrap();
                for _ in 0..n {
                    vals.push(guard.rng.next_f32());
                }
            }
            emit_f32(py, &vals, sh.as_deref(), out)
        } else {
            let mut vals = Vec::with_capacity(n);
            {
                let mut guard = self.inner.lock().unwrap();
                for _ in 0..n {
                    vals.push(guard.rng.next_f64());
                }
            }
            emit_f64(py, &vals, sh.as_deref(), false, out)
        }
    }

    #[pyo3(signature = (a, size=None, replace=true, p=None, axis=0, shuffle=true))]
    #[allow(clippy::too_many_arguments)]
    fn choice<'py>(
        &self,
        py: Python<'py>,
        a: &Bound<'py, PyAny>,
        size: Option<&Bound<'py, PyAny>>,
        replace: bool,
        p: Option<&Bound<'py, PyAny>>,
        axis: isize,
        shuffle: bool,
    ) -> PyResult<Py<PyAny>> {
        let _ = shuffle;
        let probs: Option<Vec<f64>> = match p {
            None => None,
            Some(pobj) if pobj.is_none() => None,
            Some(pobj) => {
                let (pv, ps, _) = coerce_f64_param(py, pobj)?;
                if ps.len() != 1 {
                    return Err(PyValueError::new_err("p must be 1-dimensional"));
                }
                Some(pv)
            }
        };
        let sh = parse_size(size)?;
        let n_picks = sh.as_ref().map_or(1, |s| s.iter().product::<usize>());
        if !a.is_instance_of::<pyo3::types::PyBool>()
            && let Ok(pop) = a.extract::<i64>()
        {
            if pop <= 0 {
                return Err(PyValueError::new_err("a must be greater than 0"));
            }
            let picked = self
                .inner
                .lock()
                .unwrap()
                .choice_indices(pop as usize, n_picks, replace, probs.as_deref())
                .map_err(map_err)?;
            let i64_vals: Vec<i64> = picked.into_iter().map(|i| i as i64).collect();
            return emit_i64(py, &i64_vals, sh.as_deref());
        }
        let (arr, num) = number_array(py, a)?;
        if arr.ndim() == 0 {
            return Err(PyValueError::new_err("a must be 1-dimensional or greater"));
        }
        let ax = position(axis as i64, arr.ndim())
            .ok_or_else(|| PyValueError::new_err("axis out of bounds"))?;
        let picked = self
            .inner
            .lock()
            .unwrap()
            .choice_indices(arr.shape()[ax], n_picks, replace, probs.as_deref())
            .map_err(map_err)?;
        let pick_shape = sh.as_deref().unwrap_or(&[]);
        let res = index_dyn::take(&arr, &picked, pick_shape, Some(ax as isize)).map_err(map_err)?;
        emit_array(py, res, num, sh.is_none())
    }

    #[pyo3(signature = (x, axis=0))]
    fn permutation<'py>(
        &self,
        py: Python<'py>,
        x: &Bound<'py, PyAny>,
        axis: isize,
    ) -> PyResult<Py<PyAny>> {
        if !x.is_instance_of::<pyo3::types::PyBool>()
            && let Ok(n) = x.extract::<isize>()
        {
            if n < 0 {
                return Err(PyValueError::new_err("x must be >= 0"));
            }
            let n = n as usize;
            let mut idx = vec![0usize; n];
            self.inner.lock().unwrap().permute_indices(n, n, &mut idx);
            let vals: Vec<i64> = idx.into_iter().map(|v| v as i64).collect();
            return emit_i64(py, &vals, Some(&[n]));
        }
        let (arr, num) = number_array(py, x)?;
        if arr.ndim() == 0 {
            return Err(PyTypeError::new_err("x must have ndim >= 1"));
        }
        let ax = position(axis as i64, arr.ndim())
            .ok_or_else(|| PyValueError::new_err("axis out of bounds"))?;
        let len = arr.shape()[ax];
        let mut idx = vec![0usize; len];
        self.inner
            .lock()
            .unwrap()
            .permute_indices(len, len, &mut idx);
        let res = index_dyn::take(&arr, &idx, &[len], Some(ax as isize)).map_err(map_err)?;
        emit_array(py, res, num, false)
    }

    #[pyo3(signature = (x, axis=None, out=None))]
    fn permuted<'py>(
        &self,
        py: Python<'py>,
        x: &Bound<'py, PyAny>,
        axis: Option<isize>,
        out: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let (arr, num) = number_array(py, x)?;
        if arr.ndim() == 0 {
            return Err(PyValueError::new_err("x must have ndim >= 1"));
        }
        let ax = match axis {
            None => None,
            Some(ax) => Some(
                position(ax as i64, arr.ndim())
                    .ok_or_else(|| PyValueError::new_err("axis out of bounds"))?,
            ),
        };
        let given = match out {
            Some(o) if !o.is_none() => Some((o, out_array(o)?)),
            _ => None,
        };
        if let Some((_, d)) = &given
            && (d.dtype() != arr.dtype() || d.shape() != arr.shape())
        {
            return Err(PyValueError::new_err("out shape/dtype mismatch"));
        }
        let res = random_dyn::permuted(
            &mut self.inner.lock().unwrap(),
            &arr,
            ax,
            given.as_ref().map(|(_, d)| d),
        )
        .map_err(map_err)?;
        match given {
            Some((o, _)) => Ok(o.clone().unbind()),
            None => emit_array(py, res, num, false),
        }
    }

    #[pyo3(signature = (x, axis=0))]
    fn shuffle<'py>(&self, x: &Bound<'py, PyAny>, axis: isize) -> PyResult<()> {
        if x.is_instance_of::<PyList>() {
            let list = x.cast::<PyList>()?;
            let n = list.len();
            if n > 1 {
                let mut guard = self.inner.lock().unwrap();
                for i in (1..n).rev() {
                    let j = guard.rng.bounded_u64(i as u64) as usize;
                    if i != j {
                        let a = list.get_item(i)?;
                        let b = list.get_item(j)?;
                        list.set_item(i, b)?;
                        list.set_item(j, a)?;
                    }
                }
            }
            return Ok(());
        }
        let (a, _) = operand(x)
            .ok_or_else(|| PyTypeError::new_err("shuffle requires Array, ndarray, or list"))?;
        if !a.is_writeable() {
            return Err(PyValueError::new_err("array is read-only"));
        }
        if a.ndim() == 0 {
            return Err(PyValueError::new_err("x must have ndim >= 1"));
        }
        let ax = position(axis as i64, a.ndim())
            .ok_or_else(|| PyValueError::new_err("axis out of bounds"))?;
        random_dyn::shuffle(&mut self.inner.lock().unwrap(), &a, ax).map_err(map_err)
    }

    // ---------------------------------------------------------------------
    // Discrete distributions (9 methods)
    // ---------------------------------------------------------------------

    #[pyo3(signature = (n, p, size=None))]
    fn binomial<'py>(
        &self,
        py: Python<'py>,
        n: &Bound<'py, PyAny>,
        p: &Bound<'py, PyAny>,
        size: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let (vn, sn, scn) = coerce_i64_param(py, n)?;
        let (vp, sp, scp) = coerce_f64_param(py, p)?;
        let sh = resolve_sample_shape(&[&sn, &sp], size, scn && scp)?;
        let target = sh.as_deref().unwrap_or(&[]);
        let bn = broadcast_i64_coords(&vn, &sn, target)?;
        let bp = broadcast_param_coords(&vp, &sp, target)?;
        let cnt: usize = target
            .iter()
            .product::<usize>()
            .max(usize::from(sh.is_none()));
        let mut out = Vec::with_capacity(cnt);
        if !target.contains(&0) {
            let mut guard = self.inner.lock().unwrap();
            for (&ni, &pi) in bn.iter().zip(&bp).take(cnt) {
                out.push(guard.binomial(ni, pi).map_err(map_err)?);
            }
        }
        emit_i64(py, &out, sh.as_deref())
    }

    #[pyo3(signature = (p, size=None))]
    fn geometric<'py>(
        &self,
        py: Python<'py>,
        p: &Bound<'py, PyAny>,
        size: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        sample_1_f64_to_i64(&self.inner, py, p, size, Generator::geometric)
    }

    #[pyo3(signature = (ngood, nbad, nsample, size=None))]
    fn hypergeometric<'py>(
        &self,
        py: Python<'py>,
        ngood: &Bound<'py, PyAny>,
        nbad: &Bound<'py, PyAny>,
        nsample: &Bound<'py, PyAny>,
        size: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let (v1, s1, sc1) = coerce_i64_param(py, ngood)?;
        let (v2, s2, sc2) = coerce_i64_param(py, nbad)?;
        let (v3, s3, sc3) = coerce_i64_param(py, nsample)?;
        let sh = resolve_sample_shape(&[&s1, &s2, &s3], size, sc1 && sc2 && sc3)?;
        let target = sh.as_deref().unwrap_or(&[]);
        let b1 = broadcast_i64_coords(&v1, &s1, target)?;
        let b2 = broadcast_i64_coords(&v2, &s2, target)?;
        let b3 = broadcast_i64_coords(&v3, &s3, target)?;
        let cnt: usize = target
            .iter()
            .product::<usize>()
            .max(usize::from(sh.is_none()));
        let mut out = Vec::with_capacity(cnt);
        if !target.contains(&0) {
            let mut guard = self.inner.lock().unwrap();
            for i in 0..cnt {
                out.push(guard.hypergeometric(b1[i], b2[i], b3[i]).map_err(map_err)?);
            }
        }
        emit_i64(py, &out, sh.as_deref())
    }

    #[pyo3(signature = (p, size=None))]
    fn logseries<'py>(
        &self,
        py: Python<'py>,
        p: &Bound<'py, PyAny>,
        size: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        sample_1_f64_to_i64(&self.inner, py, p, size, Generator::logseries)
    }

    #[pyo3(signature = (n, pvals, size=None))]
    fn multinomial<'py>(
        &self,
        py: Python<'py>,
        n: i64,
        pvals: &Bound<'py, PyAny>,
        size: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let (pv, psh, _) = coerce_f64_param(py, pvals)?;
        if psh.len() != 1 {
            return Err(PyValueError::new_err("pvals must be 1-dimensional"));
        }
        let k = psh[0];
        let mut sh = parse_size(size)?.unwrap_or_default();
        let batch: usize = sh.iter().product::<usize>().max(1);
        sh.push(k);
        let mut out = Vec::with_capacity(batch * k);
        if !sh.contains(&0) {
            let mut guard = self.inner.lock().unwrap();
            for _ in 0..batch {
                out.extend(guard.multinomial(n, &pv).map_err(map_err)?);
            }
        }
        emit_i64(py, &out, Some(&sh))
    }

    #[pyo3(signature = (colors, nsample, size=None, method="marginals"))]
    fn multivariate_hypergeometric<'py>(
        &self,
        py: Python<'py>,
        colors: &Bound<'py, PyAny>,
        nsample: i64,
        size: Option<&Bound<'py, PyAny>>,
        method: &str,
    ) -> PyResult<Py<PyAny>> {
        if method != "marginals" && method != "count" {
            return Err(PyValueError::new_err(
                "method must be 'marginals' or 'count'",
            ));
        }
        let (cv, csh, _) = coerce_i64_param(py, colors)?;
        if csh.len() != 1 {
            return Err(PyValueError::new_err("colors must be 1-dimensional"));
        }
        let k = csh[0];
        let mut sh = parse_size(size)?.unwrap_or_default();
        let batch: usize = sh.iter().product::<usize>().max(1);
        sh.push(k);
        let mut out = Vec::with_capacity(batch * k);
        if !sh.contains(&0) {
            let mut guard = self.inner.lock().unwrap();
            for _ in 0..batch {
                out.extend(
                    guard
                        .multivariate_hypergeometric(&cv, nsample)
                        .map_err(map_err)?,
                );
            }
        }
        emit_i64(py, &out, Some(&sh))
    }

    #[pyo3(signature = (n, p, size=None))]
    fn negative_binomial<'py>(
        &self,
        py: Python<'py>,
        n: &Bound<'py, PyAny>,
        p: &Bound<'py, PyAny>,
        size: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let (v1, s1, sc1) = coerce_f64_param(py, n)?;
        let (v2, s2, sc2) = coerce_f64_param(py, p)?;
        let sh = resolve_sample_shape(&[&s1, &s2], size, sc1 && sc2)?;
        let target = sh.as_deref().unwrap_or(&[]);
        let b1 = broadcast_param_coords(&v1, &s1, target)?;
        let b2 = broadcast_param_coords(&v2, &s2, target)?;
        let cnt: usize = target
            .iter()
            .product::<usize>()
            .max(usize::from(sh.is_none()));
        let mut out = Vec::with_capacity(cnt);
        if !target.contains(&0) {
            let mut guard = self.inner.lock().unwrap();
            for (&a, &b) in b1.iter().zip(&b2).take(cnt) {
                out.push(guard.negative_binomial(a, b).map_err(map_err)?);
            }
        }
        emit_i64(py, &out, sh.as_deref())
    }

    #[pyo3(signature = (lam=None, size=None))]
    fn poisson<'py>(
        &self,
        py: Python<'py>,
        lam: Option<&Bound<'py, PyAny>>,
        size: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        match lam {
            None => {
                let sh = parse_size(size)?;
                let cnt = sh.as_ref().map_or(1, |s| s.iter().product::<usize>());
                let mut out = Vec::with_capacity(cnt);
                {
                    let mut guard = self.inner.lock().unwrap();
                    for _ in 0..cnt {
                        out.push(guard.poisson(1.0).map_err(map_err)?);
                    }
                }
                emit_i64(py, &out, sh.as_deref())
            }
            Some(l) => sample_1_f64_to_i64(&self.inner, py, l, size, Generator::poisson),
        }
    }

    #[pyo3(signature = (a, size=None))]
    fn zipf<'py>(
        &self,
        py: Python<'py>,
        a: &Bound<'py, PyAny>,
        size: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        sample_1_f64_to_i64(&self.inner, py, a, size, Generator::zipf)
    }

    // ---------------------------------------------------------------------
    // Continuous & Multivariate distributions (27 methods)
    // ---------------------------------------------------------------------

    #[pyo3(signature = (size=None, dtype=None, out=None))]
    fn standard_normal<'py>(
        &self,
        py: Python<'py>,
        size: Option<&Bound<'py, PyAny>>,
        dtype: Option<&Bound<'py, PyAny>>,
        out: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let is_f32 = parse_float_dtype(py, dtype)?;
        let sh = sample_shape(size, out)?;
        let n = sh.as_ref().map_or(1, |s| s.iter().product::<usize>());
        let mut vals = Vec::with_capacity(n);
        {
            let mut guard = self.inner.lock().unwrap();
            for _ in 0..n {
                vals.push(guard.standard_normal());
            }
        }
        emit_f64(py, &vals, sh.as_deref(), is_f32, out)
    }

    #[pyo3(signature = (loc=None, scale=None, size=None))]
    fn normal<'py>(
        &self,
        py: Python<'py>,
        loc: Option<&Bound<'py, PyAny>>,
        scale: Option<&Bound<'py, PyAny>>,
        size: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        match (loc, scale) {
            (None, None) => self.standard_normal(py, size, None, None),
            (Some(l), None) => sample_1_f64(&self.inner, py, l, size, |g, a| g.normal(a, 1.0)),
            (None, Some(s)) => sample_1_f64(&self.inner, py, s, size, |g, b| g.normal(0.0, b)),
            (Some(l), Some(s)) => sample_2_f64(&self.inner, py, l, s, size, Generator::normal),
        }
    }

    #[pyo3(signature = (size=None, dtype=None, method="zig", out=None))]
    fn standard_exponential<'py>(
        &self,
        py: Python<'py>,
        size: Option<&Bound<'py, PyAny>>,
        dtype: Option<&Bound<'py, PyAny>>,
        method: &str,
        out: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        if method != "zig" && method != "inv" {
            return Err(PyValueError::new_err("method must be 'zig' or 'inv'"));
        }
        let is_f32 = parse_float_dtype(py, dtype)?;
        let sh = sample_shape(size, out)?;
        let n = sh.as_ref().map_or(1, |s| s.iter().product::<usize>());
        let mut vals = Vec::with_capacity(n);
        {
            let mut guard = self.inner.lock().unwrap();
            for _ in 0..n {
                vals.push(guard.standard_exponential());
            }
        }
        emit_f64(py, &vals, sh.as_deref(), is_f32, out)
    }

    #[pyo3(signature = (scale=None, size=None))]
    fn exponential<'py>(
        &self,
        py: Python<'py>,
        scale: Option<&Bound<'py, PyAny>>,
        size: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        match scale {
            None => self.standard_exponential(py, size, None, "zig", None),
            Some(s) => sample_1_f64(&self.inner, py, s, size, Generator::exponential),
        }
    }

    #[pyo3(signature = (shape, size=None, dtype=None, out=None))]
    fn standard_gamma<'py>(
        &self,
        py: Python<'py>,
        shape: &Bound<'py, PyAny>,
        size: Option<&Bound<'py, PyAny>>,
        dtype: Option<&Bound<'py, PyAny>>,
        out: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let is_f32 = parse_float_dtype(py, dtype)?;
        let (v1, s1, sc1) = coerce_f64_param(py, shape)?;
        let sh = match (resolve_sample_shape(&[&s1], size, sc1)?, out) {
            (Some(s), _) => Some(s),
            (None, Some(o)) => Some(out_array(o)?.shape().to_vec()),
            (None, None) => None,
        };
        let target = sh.as_deref().unwrap_or(&[]);
        let b1 = broadcast_param_coords(&v1, &s1, target)?;
        let n: usize = target
            .iter()
            .product::<usize>()
            .max(usize::from(sh.is_none()));
        let mut vals = Vec::with_capacity(n);
        if !target.contains(&0) {
            let mut guard = self.inner.lock().unwrap();
            for &a in b1.iter().take(n) {
                vals.push(guard.standard_gamma(a).map_err(map_err)?);
            }
        }
        emit_f64(py, &vals, sh.as_deref(), is_f32, out)
    }

    #[pyo3(signature = (shape, scale=None, size=None))]
    fn gamma<'py>(
        &self,
        py: Python<'py>,
        shape: &Bound<'py, PyAny>,
        scale: Option<&Bound<'py, PyAny>>,
        size: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        match scale {
            None => sample_1_f64(&self.inner, py, shape, size, Generator::standard_gamma),
            Some(s) => sample_2_f64(&self.inner, py, shape, s, size, Generator::gamma),
        }
    }

    #[pyo3(signature = (a, b, size=None))]
    fn beta<'py>(
        &self,
        py: Python<'py>,
        a: &Bound<'py, PyAny>,
        b: &Bound<'py, PyAny>,
        size: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        sample_2_f64(&self.inner, py, a, b, size, Generator::beta)
    }

    #[pyo3(signature = (df, size=None))]
    fn chisquare<'py>(
        &self,
        py: Python<'py>,
        df: &Bound<'py, PyAny>,
        size: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        sample_1_f64(&self.inner, py, df, size, Generator::chisquare)
    }

    #[pyo3(signature = (alpha, size=None))]
    fn dirichlet<'py>(
        &self,
        py: Python<'py>,
        alpha: &Bound<'py, PyAny>,
        size: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let (av, ash, _) = coerce_f64_param(py, alpha)?;
        if ash.len() != 1 {
            return Err(PyValueError::new_err("alpha must be 1-dimensional"));
        }
        let k = ash[0];
        let mut sh = parse_size(size)?.unwrap_or_default();
        let batch: usize = sh.iter().product::<usize>().max(1);
        sh.push(k);
        let mut out = Vec::with_capacity(batch * k);
        if !sh.contains(&0) {
            let mut guard = self.inner.lock().unwrap();
            for _ in 0..batch {
                out.extend(guard.dirichlet(&av).map_err(map_err)?);
            }
        }
        emit_f64(py, &out, Some(&sh), false, None)
    }

    #[pyo3(signature = (dfnum, dfden, size=None))]
    fn f<'py>(
        &self,
        py: Python<'py>,
        dfnum: &Bound<'py, PyAny>,
        dfden: &Bound<'py, PyAny>,
        size: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        sample_2_f64(&self.inner, py, dfnum, dfden, size, Generator::f)
    }

    #[pyo3(signature = (loc=None, scale=None, size=None))]
    fn gumbel<'py>(
        &self,
        py: Python<'py>,
        loc: Option<&Bound<'py, PyAny>>,
        scale: Option<&Bound<'py, PyAny>>,
        size: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        two_opt_f64(
            &self.inner,
            py,
            loc,
            0.0,
            scale,
            1.0,
            size,
            Generator::gumbel,
        )
    }

    #[pyo3(signature = (loc=None, scale=None, size=None))]
    fn laplace<'py>(
        &self,
        py: Python<'py>,
        loc: Option<&Bound<'py, PyAny>>,
        scale: Option<&Bound<'py, PyAny>>,
        size: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        two_opt_f64(
            &self.inner,
            py,
            loc,
            0.0,
            scale,
            1.0,
            size,
            Generator::laplace,
        )
    }

    #[pyo3(signature = (loc=None, scale=None, size=None))]
    fn logistic<'py>(
        &self,
        py: Python<'py>,
        loc: Option<&Bound<'py, PyAny>>,
        scale: Option<&Bound<'py, PyAny>>,
        size: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        two_opt_f64(
            &self.inner,
            py,
            loc,
            0.0,
            scale,
            1.0,
            size,
            Generator::logistic,
        )
    }

    #[pyo3(signature = (mean=None, sigma=None, size=None))]
    fn lognormal<'py>(
        &self,
        py: Python<'py>,
        mean: Option<&Bound<'py, PyAny>>,
        sigma: Option<&Bound<'py, PyAny>>,
        size: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        two_opt_f64(
            &self.inner,
            py,
            mean,
            0.0,
            sigma,
            1.0,
            size,
            Generator::lognormal,
        )
    }

    #[pyo3(signature = (mean, cov, size=None, check_valid="warn", tol=1e-8, method="svd"))]
    #[allow(clippy::too_many_arguments)]
    fn multivariate_normal<'py>(
        &self,
        py: Python<'py>,
        mean: &Bound<'py, PyAny>,
        cov: &Bound<'py, PyAny>,
        size: Option<&Bound<'py, PyAny>>,
        check_valid: &str,
        tol: f64,
        method: &str,
    ) -> PyResult<Py<PyAny>> {
        let m_kind = match method {
            "svd" => MvNormMethod::Svd,
            "eigh" => MvNormMethod::Eigh,
            "cholesky" => MvNormMethod::Cholesky,
            _ => {
                return Err(PyValueError::new_err(
                    "method must be 'svd', 'eigh', or 'cholesky'",
                ));
            }
        };
        let check_psd = match check_valid {
            "raise" => true,
            "warn" | "ignore" => false,
            _ => {
                return Err(PyValueError::new_err(
                    "check_valid must be 'warn', 'raise', or 'ignore'",
                ));
            }
        };
        let (mv, msh, _) = coerce_f64_param(py, mean)?;
        let (cv, csh, _) = coerce_f64_param(py, cov)?;
        if msh.len() != 1 || csh.len() != 2 {
            return Err(PyValueError::new_err("mean must be 1D and cov must be 2D"));
        }
        let d = msh[0];
        let cov_arr = Array::from_vec(cv, &csh).map_err(map_err)?;
        let mut sh = parse_size(size)?.unwrap_or_default();
        let n_samples: usize = sh.iter().product::<usize>().max(1);
        sh.push(d);
        let res = self
            .inner
            .lock()
            .unwrap()
            .multivariate_normal(&mv, &cov_arr, n_samples, tol, m_kind, check_psd)
            .map_err(map_err)?;
        emit_f64(py, res.as_slice(), Some(&sh), false, None)
    }

    #[pyo3(signature = (df, nonc, size=None))]
    fn noncentral_chisquare<'py>(
        &self,
        py: Python<'py>,
        df: &Bound<'py, PyAny>,
        nonc: &Bound<'py, PyAny>,
        size: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        sample_2_f64(
            &self.inner,
            py,
            df,
            nonc,
            size,
            Generator::noncentral_chisquare,
        )
    }

    #[pyo3(signature = (dfnum, dfden, nonc, size=None))]
    fn noncentral_f<'py>(
        &self,
        py: Python<'py>,
        dfnum: &Bound<'py, PyAny>,
        dfden: &Bound<'py, PyAny>,
        nonc: &Bound<'py, PyAny>,
        size: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        sample_3_f64(
            &self.inner,
            py,
            dfnum,
            dfden,
            nonc,
            size,
            Generator::noncentral_f,
        )
    }

    #[pyo3(signature = (a, size=None))]
    fn pareto<'py>(
        &self,
        py: Python<'py>,
        a: &Bound<'py, PyAny>,
        size: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        sample_1_f64(&self.inner, py, a, size, Generator::pareto)
    }

    #[pyo3(signature = (a, size=None))]
    fn power<'py>(
        &self,
        py: Python<'py>,
        a: &Bound<'py, PyAny>,
        size: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        sample_1_f64(&self.inner, py, a, size, Generator::power)
    }

    #[pyo3(signature = (scale=None, size=None))]
    fn rayleigh<'py>(
        &self,
        py: Python<'py>,
        scale: Option<&Bound<'py, PyAny>>,
        size: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        match scale {
            None => one_opt_f64(&self.inner, py, None, 1.0, size, Generator::rayleigh),
            Some(s) => sample_1_f64(&self.inner, py, s, size, Generator::rayleigh),
        }
    }

    #[pyo3(signature = (size=None))]
    fn standard_cauchy<'py>(
        &self,
        py: Python<'py>,
        size: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let sh = parse_size(size)?;
        let n = sh.as_ref().map_or(1, |s| s.iter().product::<usize>());
        let mut vals = Vec::with_capacity(n);
        {
            let mut guard = self.inner.lock().unwrap();
            for _ in 0..n {
                vals.push(guard.standard_cauchy());
            }
        }
        emit_f64(py, &vals, sh.as_deref(), false, None)
    }

    #[pyo3(signature = (df, size=None))]
    fn standard_t<'py>(
        &self,
        py: Python<'py>,
        df: &Bound<'py, PyAny>,
        size: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        sample_1_f64(&self.inner, py, df, size, Generator::standard_t)
    }

    #[pyo3(signature = (left, mode, right, size=None))]
    fn triangular<'py>(
        &self,
        py: Python<'py>,
        left: &Bound<'py, PyAny>,
        mode: &Bound<'py, PyAny>,
        right: &Bound<'py, PyAny>,
        size: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        sample_3_f64(
            &self.inner,
            py,
            left,
            mode,
            right,
            size,
            Generator::triangular,
        )
    }

    #[pyo3(signature = (low=None, high=None, size=None))]
    fn uniform<'py>(
        &self,
        py: Python<'py>,
        low: Option<&Bound<'py, PyAny>>,
        high: Option<&Bound<'py, PyAny>>,
        size: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        two_opt_f64(
            &self.inner,
            py,
            low,
            0.0,
            high,
            1.0,
            size,
            Generator::uniform,
        )
    }

    #[pyo3(signature = (mu, kappa, size=None))]
    fn vonmises<'py>(
        &self,
        py: Python<'py>,
        mu: &Bound<'py, PyAny>,
        kappa: &Bound<'py, PyAny>,
        size: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        sample_2_f64(&self.inner, py, mu, kappa, size, Generator::vonmises)
    }

    #[pyo3(signature = (mean, scale, size=None))]
    fn wald<'py>(
        &self,
        py: Python<'py>,
        mean: &Bound<'py, PyAny>,
        scale: &Bound<'py, PyAny>,
        size: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        sample_2_f64(&self.inner, py, mean, scale, size, Generator::wald)
    }

    #[pyo3(signature = (a, size=None))]
    fn weibull<'py>(
        &self,
        py: Python<'py>,
        a: &Bound<'py, PyAny>,
        size: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        sample_1_f64(&self.inner, py, a, size, Generator::weibull)
    }
}

fn check_int_bounds(lo: i64, hi: i64, endpoint: bool) -> PyResult<u64> {
    let diff = hi
        .checked_sub(lo)
        .ok_or_else(|| PyValueError::new_err("integer range overflow"))?;
    if endpoint {
        if diff < 0 {
            return Err(PyValueError::new_err("low > high"));
        }
        Ok(diff as u64)
    } else {
        if diff <= 0 {
            return Err(PyValueError::new_err("low >= high"));
        }
        Ok((diff - 1) as u64)
    }
}

/// The element type of an integer `Kind` that `parse_dtype` gives.
fn dtype_of(kind: Kind) -> DType {
    match kind {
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
    }
}

/// [`input_array`] of a type numers knows.
fn number_array(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<(DynArray, c_int)> {
    let (a, num) = input_array(py, obj)?;
    type_num(a.dtype()).ok_or_else(|| PyTypeError::new_err("unsupported dtype"))?;
    Ok((a, num))
}

fn one_opt_f64<'py>(
    rng: &Arc<Mutex<Generator>>,
    py: Python<'py>,
    p: Option<&Bound<'py, PyAny>>,
    def: f64,
    size: Option<&Bound<'py, PyAny>>,
    mut draw: impl FnMut(&mut Generator, f64) -> numers::Result<f64>,
) -> PyResult<Py<PyAny>> {
    match p {
        Some(obj) => sample_1_f64(rng, py, obj, size, draw),
        None => {
            let sh = parse_size(size)?;
            let n = sh.as_ref().map_or(1, |s| s.iter().product::<usize>());
            let mut vals = Vec::with_capacity(n);
            {
                let mut guard = rng.lock().unwrap();
                for _ in 0..n {
                    vals.push(draw(&mut guard, def).map_err(map_err)?);
                }
            }
            emit_f64(py, &vals, sh.as_deref(), false, None)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn two_opt_f64<'py>(
    rng: &Arc<Mutex<Generator>>,
    py: Python<'py>,
    p1: Option<&Bound<'py, PyAny>>,
    d1: f64,
    p2: Option<&Bound<'py, PyAny>>,
    d2: f64,
    size: Option<&Bound<'py, PyAny>>,
    mut draw: impl FnMut(&mut Generator, f64, f64) -> numers::Result<f64>,
) -> PyResult<Py<PyAny>> {
    match (p1, p2) {
        (None, None) => {
            let sh = parse_size(size)?;
            let n = sh.as_ref().map_or(1, |s| s.iter().product::<usize>());
            let mut vals = Vec::with_capacity(n);
            {
                let mut guard = rng.lock().unwrap();
                for _ in 0..n {
                    vals.push(draw(&mut guard, d1, d2).map_err(map_err)?);
                }
            }
            emit_f64(py, &vals, sh.as_deref(), false, None)
        }
        (Some(a), None) => sample_1_f64(rng, py, a, size, |g, av| draw(g, av, d2)),
        (None, Some(b)) => sample_1_f64(rng, py, b, size, |g, bv| draw(g, d1, bv)),
        (Some(a), Some(b)) => sample_2_f64(rng, py, a, b, size, draw),
    }
}

/// NumPy's array of a sequence such as a list: where Python objects become arrays.
fn ensure_array<'py>(py: Python<'py>, obj: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let arr = unsafe {
        PY_ARRAY_API.PyArray_FromAny(
            py,
            obj.as_ptr(),
            null_mut(),
            0,
            MAX_NDIM as c_int,
            0,
            null_mut(),
        )
    };
    if arr.is_null() {
        return Err(PyErr::fetch(py));
    }
    Ok(unsafe { Bound::from_owned_ptr(py, arr) })
}

fn make_py_gen(py: Python<'_>, ss: SeedSequence) -> Output {
    let engine = Generator::from_pcg64(Pcg64::from_seed_sequence(ss));
    let py_gen = PyGenerator {
        inner: Arc::new(Mutex::new(engine)),
    };
    Py::new(py, py_gen).ok().map(Py::into_ptr)
}

// =========================================================================
// Top-level entry point: `numpy.random.default_rng`
// =========================================================================

pub unsafe fn default_rng(
    py: Python<'_>,
    _t: &Types,
    args: &[*mut PyObject],
    named: &Named,
) -> Output {
    unsafe {
        let [seed_o] = arguments([c"seed"], 1, args, named)?;
        if seed_o.is_null() || seed_o == ffi::Py_None() {
            let py_gen = PyGenerator {
                inner: Arc::new(Mutex::new(Generator::from_entropy())),
            };
            return Py::new(py, py_gen).ok().map(Py::into_ptr);
        }
        let seed_b = Bound::from_borrowed_ptr(py, seed_o);
        if seed_b.is_instance_of::<PyGenerator>() {
            ffi::Py_INCREF(seed_o);
            return Some(seed_o);
        }
        if seed_b.is_instance_of::<PyPcg64>() {
            let Ok(pcg) = seed_b.extract::<PyRef<'_, PyPcg64>>() else {
                return None;
            };
            let py_gen = PyGenerator {
                inner: pcg.inner.clone(),
            };
            return Py::new(py, py_gen).ok().map(Py::into_ptr);
        }
        if seed_b.is_instance_of::<PySeedSequence>() {
            let Ok(ss) = seed_b.extract::<PyRef<'_, PySeedSequence>>() else {
                return None;
            };
            return make_py_gen(py, ss.inner.clone());
        }
        if let Ok(words_opt) = parse_seed_words(&seed_b) {
            return make_py_gen(py, SeedSequence::from_words(words_opt, Vec::new(), 4));
        }
        // Handle NumPy/numers integer arrays as seed sequences; leave foreign BitGenerators to NumPy.
        if let Some(a) = crate::bridge::dyn_array(&seed_b)
            && matches!(
                a.dtype(),
                DType::I8
                    | DType::U8
                    | DType::I16
                    | DType::U16
                    | DType::I32
                    | DType::U32
                    | DType::I64
                    | DType::U64
            )
        {
            let vals = a.astype(DType::I64).ok()?.to_vec::<i64>()?;
            let mut words = Vec::with_capacity(vals.len() * 2);
            for v in vals {
                if v < 0 {
                    return None; // NumPy raises ValueError for negative seed words
                }
                let u = v as u64;
                words.push(u as u32);
                if (u >> 32) != 0 {
                    words.push((u >> 32) as u32);
                }
            }
            return make_py_gen(py, SeedSequence::from_words(Some(words), Vec::new(), 4));
        }
        None
    }
}
