//! Python bindings for modern NumPy RNG: `SeedSequence`, `PCG64`, `Generator` (44 methods),
//! and `numpy.random.default_rng`.

use std::ffi::c_int;
use std::ptr::null_mut;
use std::sync::{Arc, Mutex};

use numers::raw::{RawBool, broadcast_shape, broadcast_strides, copy_strided_c};
use numers::{Array, Generator, MAX_NDIM, MvNormMethod, Pcg64, SeedSequence, broadcast_shapes};
use numpy::npyffi::{NPY_ARRAY_WRITEABLE, PY_ARRAY_API};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::ffi::{self, PyObject};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList, PyTuple};

use crate::array::{Types, fields, types};
use crate::create_fn::parse_dtype;
use crate::function::{Named, arguments};
use crate::operand::{Kind, Operand};
use crate::sort::{position, target};
use crate::ufunc::{WARN_ON_WRITE, memory_order, new_array};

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

fn check_out_f64<'py>(
    py: Python<'py>,
    out: &Bound<'py, PyAny>,
    shape: &[usize],
    expect_f32: bool,
) -> PyResult<(*mut PyObject, bool)> {
    let t = types(py);
    let ptr = out.as_ptr();
    unsafe {
        let f =
            fields(t, ptr).ok_or_else(|| PyTypeError::new_err("out must be an ndarray/Array"))?;
        let op = Operand::from_array(f)
            .ok_or_else(|| PyTypeError::new_err("unsupported out array dtype"))?;
        let want_kind = if expect_f32 { Kind::F32 } else { Kind::F64 };
        if op.kind != want_kind {
            return Err(PyTypeError::new_err("out dtype mismatch"));
        }
        if op.shape() != shape {
            return Err(PyValueError::new_err("out shape mismatch"));
        }
        if f.flags & (NPY_ARRAY_WRITEABLE | WARN_ON_WRITE) != NPY_ARRAY_WRITEABLE {
            return Err(PyValueError::new_err("out array is not writeable"));
        }
        let es = op.elements(op.shape());
        let is_c = op.ndim == 0 || memory_order(op.shape(), &[&es[..op.ndim]]) == Some(0);
        Ok((ptr, is_c))
    }
}

/// Allocates either a scalar `ndarray`/`Array` or Python float from `f64` samples.
fn emit_f64<'py>(
    py: Python<'py>,
    data: &[f64],
    shape: Option<&[usize]>,
    is_f32: bool,
    out: Option<&Bound<'py, PyAny>>,
) -> PyResult<Py<PyAny>> {
    if let Some(out_obj) = out {
        let target_shape = shape.ok_or_else(|| PyValueError::new_err("out requires shape"))?;
        let (ptr, is_c) = check_out_f64(py, out_obj, target_shape, is_f32)?;
        if !target_shape.contains(&0) {
            unsafe {
                let (dst, strides) = if is_f32 {
                    let (p, s) = target::<f32>(ptr);
                    (p.cast::<u8>(), s)
                } else {
                    let (p, s) = target::<f64>(ptr);
                    (p.cast::<u8>(), s)
                };
                if is_c {
                    if is_f32 {
                        let d = std::slice::from_raw_parts_mut(dst.cast::<f32>(), data.len());
                        for (o, &v) in d.iter_mut().zip(data) {
                            *o = v as f32;
                        }
                    } else {
                        dst.cast::<f64>()
                            .copy_from_nonoverlapping(data.as_ptr(), data.len());
                    }
                } else {
                    let sz = if is_f32 { 4 } else { 8 };
                    let es: Vec<isize> = strides[..target_shape.len()]
                        .iter()
                        .map(|s| s / sz)
                        .collect();
                    let tmp_f32: Vec<f32>;
                    let src_ptr = if is_f32 {
                        tmp_f32 = data.iter().map(|&v| v as f32).collect();
                        tmp_f32.as_ptr().cast()
                    } else {
                        data.as_ptr().cast()
                    };
                    let ces = c_elem_strides(target_shape);
                    numers::raw::copy_strided_to(
                        target_shape,
                        (src_ptr, &ces),
                        (dst, &es),
                        sz as usize,
                    );
                }
            }
        }
        return Ok(out_obj.clone().unbind());
    }
    let Some(sh) = shape else {
        return Ok(data[0].into_pyobject(py)?.into_any().unbind());
    };
    let t = types(py);
    let type_num = if is_f32 {
        Kind::F32.type_num()
    } else {
        Kind::F64.type_num()
    };
    unsafe {
        let obj = alloc_nd_or_0d(py, t, type_num, sh)?;
        if !sh.contains(&0) {
            if is_f32 {
                let (dst, _) = target::<f32>(obj);
                let slice = std::slice::from_raw_parts_mut(dst, data.len());
                for (o, &v) in slice.iter_mut().zip(data) {
                    *o = v as f32;
                }
            } else {
                let (dst, _) = target::<f64>(obj);
                dst.copy_from_nonoverlapping(data.as_ptr(), data.len());
            }
        }
        Ok(Bound::from_owned_ptr(py, obj).unbind())
    }
}

fn emit_f32<'py>(
    py: Python<'py>,
    data: &[f32],
    shape: Option<&[usize]>,
    out: Option<&Bound<'py, PyAny>>,
) -> PyResult<Py<PyAny>> {
    if let Some(out_obj) = out {
        let target_shape = shape.ok_or_else(|| PyValueError::new_err("out requires shape"))?;
        let (ptr, is_c) = check_out_f64(py, out_obj, target_shape, true)?;
        if !target_shape.contains(&0) {
            unsafe {
                let (dst, strides) = target::<f32>(ptr);
                if is_c {
                    dst.copy_from_nonoverlapping(data.as_ptr(), data.len());
                } else {
                    let es: Vec<isize> = strides[..target_shape.len()]
                        .iter()
                        .map(|s| s / 4)
                        .collect();
                    let ces = c_elem_strides(target_shape);
                    numers::raw::copy_strided_to(
                        target_shape,
                        (data.as_ptr().cast(), &ces),
                        (dst.cast(), &es),
                        4,
                    );
                }
            }
        }
        return Ok(out_obj.clone().unbind());
    }
    let Some(sh) = shape else {
        return Ok((data[0] as f64).into_pyobject(py)?.into_any().unbind());
    };
    let t = types(py);
    unsafe {
        let obj = alloc_nd_or_0d(py, t, Kind::F32.type_num(), sh)?;
        if !sh.contains(&0) {
            target::<f32>(obj)
                .0
                .copy_from_nonoverlapping(data.as_ptr(), data.len());
        }
        Ok(Bound::from_owned_ptr(py, obj).unbind())
    }
}

fn emit_i64<'py>(py: Python<'py>, data: &[i64], shape: Option<&[usize]>) -> PyResult<Py<PyAny>> {
    let Some(sh) = shape else {
        return Ok(data[0].into_pyobject(py)?.into_any().unbind());
    };
    let t = types(py);
    unsafe {
        let obj = alloc_nd_or_0d(py, t, Kind::I64.type_num(), sh)?;
        if !sh.contains(&0) {
            target::<i64>(obj)
                .0
                .copy_from_nonoverlapping(data.as_ptr(), data.len());
        }
        Ok(Bound::from_owned_ptr(py, obj).unbind())
    }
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
    let t = types(py);
    let ptr = obj.as_ptr();
    unsafe {
        let tmp = if let Some(f) = fields(t, ptr) {
            let _ = f;
            None
        } else {
            let arr = PY_ARRAY_API.PyArray_FromAny(
                py,
                ptr,
                null_mut(),
                0,
                MAX_NDIM as c_int,
                0,
                null_mut(),
            );
            if arr.is_null() {
                ffi::PyErr_Clear();
                return Err(PyTypeError::new_err("expected float or numeric array"));
            }
            Some(Bound::from_owned_ptr(py, arr))
        };
        let target_ptr = tmp.as_ref().map_or(ptr, |b| b.as_ptr());
        let f = fields(t, target_ptr).ok_or_else(|| PyTypeError::new_err("invalid array"))?;
        let mut op =
            Operand::from_array(f).ok_or_else(|| PyTypeError::new_err("unsupported dtype"))?;
        let shape = op.shape().to_vec();
        op.convert(Kind::F64);
        let es = op.elements(&shape);
        let total: usize = shape.iter().product::<usize>().max(1);
        let mut data = vec![0.0f64; total];
        if !shape.contains(&0) {
            if shape.is_empty() {
                data[0] = *op.data().cast::<f64>();
            } else {
                copy_strided_c(
                    &shape,
                    op.data(),
                    &es[..op.ndim],
                    data.as_mut_ptr().cast(),
                    8,
                );
            }
        }
        let is_empty = shape.is_empty();
        Ok((data, shape, is_empty))
    }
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
        let t = types(py);
        let obj = unsafe { alloc_nd_or_0d(py, t, Kind::U32.type_num(), &[self.inner.pool.len()])? };
        unsafe {
            target::<u32>(obj)
                .0
                .copy_from_nonoverlapping(self.inner.pool.as_ptr(), self.inner.pool.len());
            Ok(Bound::from_owned_ptr(py, obj).unbind())
        }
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
        let t = types(py);
        if is_u64 {
            let v = self.inner.generate_state_u64(n_words);
            unsafe {
                let obj = alloc_nd_or_0d(py, t, Kind::U64.type_num(), &[n_words])?;
                if n_words > 0 {
                    target::<u64>(obj)
                        .0
                        .copy_from_nonoverlapping(v.as_ptr(), n_words);
                }
                Ok(Bound::from_owned_ptr(py, obj).unbind())
            }
        } else {
            let v = self.inner.generate_state_u32(n_words);
            unsafe {
                let obj = alloc_nd_or_0d(py, t, Kind::U32.type_num(), &[n_words])?;
                if n_words > 0 {
                    target::<u32>(obj)
                        .0
                        .copy_from_nonoverlapping(v.as_ptr(), n_words);
                }
                Ok(Bound::from_owned_ptr(py, obj).unbind())
            }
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
        let t = types(py);
        unsafe {
            let obj = alloc_nd_or_0d(py, t, Kind::U64.type_num(), shape)?;
            if !shape.contains(&0) {
                target::<u64>(obj)
                    .0
                    .copy_from_nonoverlapping(vals.as_ptr(), vals.len());
            }
            Ok(Bound::from_owned_ptr(py, obj).unbind())
        }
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
                            i64::from(guard.rng.next_bool())
                        };
                        raw_i64.push(v);
                    }
                    Kind::I8 | Kind::U8 => {
                        let span = check_int_bounds(lo, hi, endpoint)?;
                        if span <= u8::MAX as u64 {
                            let off = guard.rng.bounded_u8(span as u8);
                            raw_i64.push(lo.wrapping_add_unsigned(off as u64));
                        } else {
                            return Err(PyValueError::new_err("out of bounds"));
                        }
                    }
                    Kind::I16 | Kind::U16 => {
                        let span = check_int_bounds(lo, hi, endpoint)?;
                        if span <= u16::MAX as u64 {
                            let off = guard.rng.bounded_u16(span as u16);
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
        let t = types(py);
        unsafe {
            let obj = alloc_nd_or_0d(py, t, type_num, &out_shape)?;
            if !out_shape.contains(&0) {
                match kind {
                    Kind::Bool => {
                        let slice = std::slice::from_raw_parts_mut(target::<RawBool>(obj).0, n);
                        for (o, &v) in slice.iter_mut().zip(&raw_i64) {
                            *o = RawBool::from(v != 0);
                        }
                    }
                    Kind::I8 => copy_cast_i64::<i8>(target::<i8>(obj).0, &raw_i64, |v| v as i8),
                    Kind::U8 => copy_cast_i64::<u8>(target::<u8>(obj).0, &raw_i64, |v| v as u8),
                    Kind::I16 => copy_cast_i64::<i16>(target::<i16>(obj).0, &raw_i64, |v| v as i16),
                    Kind::U16 => copy_cast_i64::<u16>(target::<u16>(obj).0, &raw_i64, |v| v as u16),
                    Kind::I32 => copy_cast_i64::<i32>(target::<i32>(obj).0, &raw_i64, |v| v as i32),
                    Kind::U32 => copy_cast_i64::<u32>(target::<u32>(obj).0, &raw_i64, |v| v as u32),
                    Kind::I64 => target::<i64>(obj)
                        .0
                        .copy_from_nonoverlapping(raw_i64.as_ptr(), n),
                    Kind::U64 => target::<u64>(obj)
                        .0
                        .copy_from_nonoverlapping(raw_u64.as_ptr(), n),
                    Kind::F32 | Kind::F64 => unreachable!(),
                }
            }
            Ok(Bound::from_owned_ptr(py, obj).unbind())
        }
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
        let sh = match (parse_size(size)?, out) {
            (Some(s), _) => Some(s),
            (None, Some(o)) => {
                let t = types(py);
                let f = unsafe { fields(t, o.as_ptr()) }
                    .ok_or_else(|| PyTypeError::new_err("out must be ndarray/Array"))?;
                let op = unsafe { Operand::from_array(f) }
                    .ok_or_else(|| PyTypeError::new_err("unsupported out"))?;
                Some(op.shape().to_vec())
            }
            (None, None) => None,
        };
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
        let arr_bound = ensure_array(py, a)?;
        let t = types(py);
        let arr_ptr = arr_bound.as_ptr();
        unsafe {
            let f =
                fields(t, arr_ptr).ok_or_else(|| PyTypeError::new_err("invalid choice input"))?;
            let op =
                Operand::from_array(f).ok_or_else(|| PyTypeError::new_err("unsupported dtype"))?;
            if op.ndim == 0 {
                return Err(PyValueError::new_err("a must be 1-dimensional or greater"));
            }
            let ax = position(axis as i64, op.ndim)
                .ok_or_else(|| PyValueError::new_err("axis out of bounds"))?;
            let picked = self
                .inner
                .lock()
                .unwrap()
                .choice_indices(op.shape[ax], n_picks, replace, probs.as_deref())
                .map_err(map_err)?;
            let pick_shape = sh.as_deref().unwrap_or(&[]);
            take_indices_along_axis(py, t, &op, ax, &picked, pick_shape, sh.is_none())
        }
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
        let arr_bound = ensure_array(py, x)?;
        let t = types(py);
        unsafe {
            let f =
                fields(t, arr_bound.as_ptr()).ok_or_else(|| PyTypeError::new_err("invalid x"))?;
            let op =
                Operand::from_array(f).ok_or_else(|| PyTypeError::new_err("unsupported dtype"))?;
            if op.ndim == 0 {
                return Err(PyTypeError::new_err("x must have ndim >= 1"));
            }
            let ax = position(axis as i64, op.ndim)
                .ok_or_else(|| PyValueError::new_err("axis out of bounds"))?;
            let len = op.shape[ax];
            let mut idx = vec![0usize; len];
            self.inner
                .lock()
                .unwrap()
                .permute_indices(len, len, &mut idx);
            take_indices_along_axis(py, t, &op, ax, &idx, &[len], false)
        }
    }

    #[pyo3(signature = (x, axis=None, out=None))]
    fn permuted<'py>(
        &self,
        py: Python<'py>,
        x: &Bound<'py, PyAny>,
        axis: Option<isize>,
        out: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let arr_bound = ensure_array(py, x)?;
        let t = types(py);
        unsafe {
            let f =
                fields(t, arr_bound.as_ptr()).ok_or_else(|| PyTypeError::new_err("invalid x"))?;
            let op =
                Operand::from_array(f).ok_or_else(|| PyTypeError::new_err("unsupported dtype"))?;
            if op.ndim == 0 {
                return Err(PyValueError::new_err("x must have ndim >= 1"));
            }
            let shape = op.shape();
            let sz = op.kind.size();
            let res_ptr = match out {
                None => alloc_nd_or_0d(py, t, op.type_num, shape)?,
                Some(o) if o.is_none() => alloc_nd_or_0d(py, t, op.type_num, shape)?,
                Some(o) => {
                    let of = fields(t, o.as_ptr())
                        .ok_or_else(|| PyTypeError::new_err("out must be ndarray/Array"))?;
                    let oop = Operand::from_array(of)
                        .ok_or_else(|| PyTypeError::new_err("unsupported out dtype"))?;
                    if oop.kind != op.kind || oop.shape() != shape {
                        return Err(PyValueError::new_err("out shape/dtype mismatch"));
                    }
                    ffi::Py_INCREF(o.as_ptr());
                    o.as_ptr()
                }
            };
            let es = op.elements(shape);
            let total: usize = shape.iter().product();
            let mut buf = vec![0u8; total.max(1) * sz];
            if total > 0 {
                copy_strided_c(shape, op.data(), &es[..op.ndim], buf.as_mut_ptr(), sz);
                let mut guard = self.inner.lock().unwrap();
                match axis {
                    None => permute_c_slice(&mut guard, &mut buf, total, 1, sz),
                    Some(ax_i) => {
                        let ax = position(ax_i as i64, op.ndim)
                            .ok_or_else(|| PyValueError::new_err("axis out of bounds"))?;
                        permute_along_axis_c(&mut guard, &mut buf, shape, ax, sz);
                    }
                }
                let ces = c_elem_strides(shape);
                let dst_f = fields(t, res_ptr).unwrap();
                let dst_op = Operand::from_array(dst_f).unwrap();
                let dst_es = dst_op.elements(shape);
                numers::raw::copy_strided_to(
                    shape,
                    (buf.as_ptr(), &ces),
                    (dst_op.data().cast_mut(), &dst_es[..op.ndim]),
                    sz,
                );
            }
            Ok(Bound::from_owned_ptr(py, res_ptr).unbind())
        }
    }

    #[pyo3(signature = (x, axis=0))]
    fn shuffle<'py>(&self, py: Python<'py>, x: &Bound<'py, PyAny>, axis: isize) -> PyResult<()> {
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
        let t = types(py);
        unsafe {
            let f = fields(t, x.as_ptr())
                .ok_or_else(|| PyTypeError::new_err("shuffle requires Array, ndarray, or list"))?;
            if f.flags & (NPY_ARRAY_WRITEABLE | WARN_ON_WRITE) != NPY_ARRAY_WRITEABLE {
                return Err(PyValueError::new_err("array is read-only"));
            }
            let op =
                Operand::from_array(f).ok_or_else(|| PyTypeError::new_err("unsupported dtype"))?;
            if op.ndim == 0 {
                return Err(PyValueError::new_err("x must have ndim >= 1"));
            }
            let ax = position(axis as i64, op.ndim)
                .ok_or_else(|| PyValueError::new_err("axis out of bounds"))?;
            let shape = op.shape();
            if shape.contains(&0) {
                return Ok(());
            }
            let total: usize = shape.iter().product();
            let sz = op.kind.size();
            let es = op.elements(shape);
            let mut buf = vec![0u8; total * sz];
            copy_strided_c(shape, op.data(), &es[..op.ndim], buf.as_mut_ptr(), sz);
            {
                let mut guard = self.inner.lock().unwrap();
                if ax == 0 {
                    let row_elems = total / shape[0];
                    let row_bytes = row_elems * sz;
                    for i in (1..shape[0]).rev() {
                        let j = guard.rng.bounded_u64(i as u64) as usize;
                        if i != j {
                            swap_ranges(&mut buf, i * row_bytes, j * row_bytes, row_bytes);
                        }
                    }
                } else {
                    permute_along_axis_c(&mut guard, &mut buf, shape, ax, sz);
                }
            }
            let ces = c_elem_strides(shape);
            numers::raw::copy_strided_to(
                shape,
                (buf.as_ptr(), &ces),
                (op.data().cast_mut(), &es[..op.ndim]),
                sz,
            );
            Ok(())
        }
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
        let sh = match (parse_size(size)?, out) {
            (Some(s), _) => Some(s),
            (None, Some(o)) => {
                let t = types(py);
                let f = unsafe { fields(t, o.as_ptr()) }
                    .ok_or_else(|| PyTypeError::new_err("out must be ndarray/Array"))?;
                let op = unsafe { Operand::from_array(f) }
                    .ok_or_else(|| PyTypeError::new_err("unsupported out"))?;
                Some(op.shape().to_vec())
            }
            (None, None) => None,
        };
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
        let sh = match (parse_size(size)?, out) {
            (Some(s), _) => Some(s),
            (None, Some(o)) => {
                let t = types(py);
                let f = unsafe { fields(t, o.as_ptr()) }
                    .ok_or_else(|| PyTypeError::new_err("out must be ndarray/Array"))?;
                let op = unsafe { Operand::from_array(f) }
                    .ok_or_else(|| PyTypeError::new_err("unsupported out"))?;
                Some(op.shape().to_vec())
            }
            (None, None) => None,
        };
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
            (None, Some(o)) => {
                let t = types(py);
                let f = unsafe { fields(t, o.as_ptr()) }
                    .ok_or_else(|| PyTypeError::new_err("out must be ndarray/Array"))?;
                let op = unsafe { Operand::from_array(f) }
                    .ok_or_else(|| PyTypeError::new_err("unsupported out"))?;
                Some(op.shape().to_vec())
            }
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

unsafe fn copy_cast_i64<T: Copy>(dst: *mut T, src: &[i64], f: fn(i64) -> T) {
    let out = unsafe { std::slice::from_raw_parts_mut(dst, src.len()) };
    for (o, &v) in out.iter_mut().zip(src) {
        *o = f(v);
    }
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

fn ensure_array<'py>(py: Python<'py>, obj: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let t = types(py);
    if unsafe { fields(t, obj.as_ptr()) }.is_some() {
        return Ok(obj.clone());
    }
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

unsafe fn take_indices_along_axis<'py>(
    py: Python<'py>,
    t: &Types,
    op: &Operand,
    ax: usize,
    picked: &[usize],
    pick_shape: &[usize],
    drop_axis_if_empty_pick: bool,
) -> PyResult<Py<PyAny>> {
    unsafe {
        let shape = op.shape();
        let mut out_shape = Vec::with_capacity(shape.len() + pick_shape.len());
        out_shape.extend_from_slice(&shape[..ax]);
        if !drop_axis_if_empty_pick {
            out_shape.extend_from_slice(pick_shape);
        }
        out_shape.extend_from_slice(&shape[ax + 1..]);
        if out_shape.len() > MAX_NDIM {
            return Err(PyValueError::new_err("output exceeds MAX_NDIM"));
        }
        let obj = alloc_nd_or_0d(py, t, op.type_num, &out_shape)?;
        let sz = op.kind.size();
        let es = op.elements(shape);
        let total: usize = shape.iter().product();
        let mut src_c = vec![0u8; total.max(1) * sz];
        if total > 0 && !out_shape.contains(&0) {
            copy_strided_c(shape, op.data(), &es[..op.ndim], src_c.as_mut_ptr(), sz);
            let outer: usize = shape[..ax].iter().product();
            let inner: usize = shape[ax + 1..].iter().product();
            let axis_len = shape[ax];
            let block_bytes = inner * sz;
            let dst_base = target::<u8>(obj).0;
            let mut dst_pos = 0usize;
            for o in 0..outer {
                let src_outer_off = o * axis_len * block_bytes;
                for &idx in picked {
                    dst_base.add(dst_pos).copy_from_nonoverlapping(
                        src_c.as_ptr().add(src_outer_off + idx * block_bytes),
                        block_bytes,
                    );
                    dst_pos += block_bytes;
                }
            }
        }
        if out_shape.is_empty() {
            let scalar = PY_ARRAY_API.PyArray_Return(py, obj.cast());
            return Ok(Bound::from_owned_ptr(py, scalar).unbind());
        }
        Ok(Bound::from_owned_ptr(py, obj).unbind())
    }
}

fn permute_c_slice(
    rng: &mut Generator,
    buf: &mut [u8],
    len: usize,
    stride_elems: usize,
    elem_size: usize,
) {
    let chunk = stride_elems * elem_size;
    for i in (1..len).rev() {
        let j = rng.rng.bounded_u64(i as u64) as usize;
        if i != j {
            swap_ranges(buf, i * chunk, j * chunk, chunk);
        }
    }
}

fn permute_along_axis_c(
    rng: &mut Generator,
    buf: &mut [u8],
    shape: &[usize],
    ax: usize,
    elem_size: usize,
) {
    let outer: usize = shape[..ax].iter().product();
    let len = shape[ax];
    let inner: usize = shape[ax + 1..].iter().product();
    let item_bytes = elem_size;
    let lane_stride = inner * item_bytes;
    let block_bytes = len * lane_stride;
    for o in 0..outer {
        let ob = o * block_bytes;
        for inn in 0..inner {
            let base = ob + inn * item_bytes;
            for i in (1..len).rev() {
                let j = rng.rng.bounded_u64(i as u64) as usize;
                if i != j {
                    swap_ranges(
                        buf,
                        base + i * lane_stride,
                        base + j * lane_stride,
                        item_bytes,
                    );
                }
            }
        }
    }
}

fn swap_ranges(buf: &mut [u8], a: usize, b: usize, len: usize) {
    for k in 0..len {
        buf.swap(a + k, b + k);
    }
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
        let t = types(py);
        if let Some(f) = fields(t, seed_o)
            && let Some(mut op) = Operand::from_array(f)
            && !op.kind.is_float()
            && op.kind != Kind::Bool
        {
            op.convert(Kind::I64);
            let shape = op.shape().to_vec();
            let es = op.elements(&shape);
            let total: usize = shape.iter().product::<usize>().max(1);
            let mut vals = vec![0i64; total];
            if shape.is_empty() {
                vals[0] = *op.data().cast::<i64>();
            } else if total > 0 {
                copy_strided_c(
                    &shape,
                    op.data(),
                    &es[..op.ndim],
                    vals.as_mut_ptr().cast(),
                    8,
                );
            }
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
