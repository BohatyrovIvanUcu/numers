//! The `numers.Array` type.
//!
//! It is a heap type with the exact memory layout of `numpy.ndarray`: no fields, no `__dict__` and
//! no subclasses of its own. That is what makes [`adopt`] sound.

use std::ffi::{c_char, c_int, c_void};
use std::ptr::null_mut;

use numpy::npyffi::{
    NPY_TYPES, NpyTypes, PY_ARRAY_API, PyArray_Descr, PyArrayObject, get_type_object, npy_intp,
};
use pyo3::ffi::{self, PyObject, PyTypeObject};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::PyType;

use crate::function;
use crate::linalg;
use crate::ops;
use crate::reduce;
use crate::ufunc::{self, Op, Report};

pub struct Types {
    /// `numers.Array`
    pub array: *mut PyTypeObject,
    /// `numpy.ndarray`
    pub ndarray: *mut PyTypeObject,
    /// The C slots of `numpy.ndarray` that `Array` overrides, by slot number.
    pub slots: [*mut c_void; 128],
    /// The methods of `numpy.ndarray` that `crate::reduce` overrides.
    pub methods: [*mut PyObject; 11],
    /// The scalar types such as `numpy.float64`, by type number.
    pub scalars: [*mut PyTypeObject; 13],
    /// Complex scalar types: `complex64`, `complex128`, `clongdouble`.
    pub complex_scalars: [*mut PyTypeObject; 3],
    /// The ported ufuncs, sorted by address.
    pub ufuncs: Vec<(usize, Op)>,
    /// The ufunc behind `numpy.clip`.
    pub clip: *mut PyObject,
    /// `numpy.matmul`
    pub matmul: *mut PyObject,
    /// Multi-output and mixed-input ported ufuncs.
    pub ldexp: *mut PyObject,
    pub divmod: *mut PyObject,
    pub frexp: *mut PyObject,
    pub modf: *mut PyObject,
    pub vecdot: *mut PyObject,
    pub matvec: *mut PyObject,
    pub vecmat: *mut PyObject,
    /// Those that `crate::function` overrides.
    pub others: function::Replaced,
    /// `numpy.ndarray.dot`
    pub dot: *mut PyObject,
    /// Turns floating point errors into what `numpy.errstate` asks for.
    pub report: Report,
    /// `NUMERS_ARRAY=native`: results are `numers.native.Array`, on numers' own memory.
    pub native: bool,
    /// `numers.native.Array`
    pub native_type: *mut PyTypeObject,
    /// The methods of `Array` written in Rust, ending with an empty one.
    method_defs: &'static [ffi::PyMethodDef],
}

impl Types {
    /// The methods of `Array` written in Rust.
    pub fn method_defs(&self) -> impl Iterator<Item = &'static ffi::PyMethodDef> {
        self.method_defs.iter().filter(|d| !d.ml_name.is_null())
    }
}

// SAFETY: the pointers are set once and both types live until the interpreter exits.
unsafe impl Send for Types {}
unsafe impl Sync for Types {}

static TYPES: PyOnceLock<Types> = PyOnceLock::new();

pub fn types(py: Python<'_>) -> &'static Types {
    // `Array` objects and `Function`s only exist once `create_type` has run.
    TYPES.get(py).expect("numers._numers is initialized")
}

pub fn create_type(py: Python<'_>) -> PyResult<Bound<'_, PyType>> {
    // SAFETY: plain use of the type creation API. The spec and slots may be freed afterwards,
    // the method table may not, hence the leak.
    let types = TYPES.get_or_try_init(py, || unsafe {
        let ndarray = get_type_object(py, NpyTypes::PyArray_Type);
        let base_type = Bound::from_borrowed_ptr(py, ndarray.cast());
        let (base_methods, mut methods) = reduce::methods(&base_type)?;
        let (dot, our_dot) = reduce::replace(&base_type, c"dot", linalg::dot_method)?;
        methods.push(our_dot);
        let (others, our_others) = function::methods(&base_type)?;
        methods.extend(our_others);
        methods.extend([
            ffi::PyMethodDef {
                ml_name: c"__array_wrap__".as_ptr(),
                ml_meth: ffi::PyMethodDefPointer {
                    PyCFunction: array_wrap,
                },
                ml_flags: ffi::METH_VARARGS,
                ml_doc: std::ptr::null(),
            },
            ffi::PyMethodDef {
                ml_name: c"__array_ufunc__".as_ptr(),
                ml_meth: ffi::PyMethodDefPointer {
                    PyCFunctionFastWithKeywords: ufunc::array_ufunc,
                },
                ml_flags: ffi::METH_FASTCALL | ffi::METH_KEYWORDS,
                ml_doc: std::ptr::null(),
            },
            ffi::PyMethodDef::zeroed(),
        ]);
        let methods: &'static mut [ffi::PyMethodDef] = methods.leak();
        let method_defs: &'static [ffi::PyMethodDef] = &*(methods as *const [ffi::PyMethodDef]);
        // A type that compares must say how it hashes: like `ndarray`, not at all.
        let hash = ffi::PyObject_HashNotImplemented as ffi::hashfunc as *mut c_void;
        let mut base = [null_mut(); 128];
        let mut slots = vec![
            ffi::PyType_Slot {
                slot: ffi::Py_tp_methods,
                pfunc: methods.as_mut_ptr().cast(),
            },
            ffi::PyType_Slot {
                slot: ffi::Py_tp_hash,
                pfunc: hash,
            },
        ];
        for &(slot, pfunc) in ops::SLOTS {
            base[slot as usize] = ffi::PyType_GetSlot(ndarray, slot);
            assert!(!base[slot as usize].is_null());
            slots.push(ffi::PyType_Slot { slot, pfunc });
        }
        slots.push(ffi::PyType_Slot {
            slot: 0,
            pfunc: null_mut(),
        });
        let mut spec = ffi::PyType_Spec {
            name: c"numers.Array".as_ptr(),
            basicsize: 0, // inherited
            itemsize: 0,
            flags: ffi::Py_TPFLAGS_DEFAULT as _,
            slots: slots.as_mut_ptr(),
        };
        let array = ffi::PyType_FromSpecWithBases(&mut spec, ndarray.cast());
        let array = Bound::from_owned_ptr_or_err(py, array)?;
        // NumPy prints `type(a).__name__` in front of the values: array([1, 2]).
        array.setattr("__name__", "array")?;
        // Any other subclass in a NumPy call decides the type of the result, as it would next to
        // a plain `ndarray`.
        array.setattr("__array_priority__", -1.0)?;
        let (
            report,
            ufuncs,
            [
                clip,
                matmul,
                ldexp,
                divmod,
                frexp,
                modf,
                vecdot,
                matvec,
                vecmat,
            ],
        ) = ufunc::load(py)?;
        let scalars = std::array::from_fn(|n| {
            // A new reference that is never given back: these live forever anyway.
            (*PY_ARRAY_API.PyArray_DescrFromType(py, n as c_int))
                .fields
                .typeobj
        });
        let complex_scalars = [
            NPY_TYPES::NPY_CFLOAT as c_int,
            NPY_TYPES::NPY_CDOUBLE as c_int,
            NPY_TYPES::NPY_CLONGDOUBLE as c_int,
        ]
        .map(|n| (*PY_ARRAY_API.PyArray_DescrFromType(py, n)).fields.typeobj);
        Ok::<_, PyErr>(Types {
            array: array.into_ptr().cast(),
            ndarray,
            slots: base,
            methods: base_methods,
            others,
            scalars,
            complex_scalars,
            ufuncs,
            clip,
            matmul,
            ldexp,
            divmod,
            frexp,
            modf,
            vecdot,
            matvec,
            vecmat,
            dot,
            report,
            native: std::env::var_os("NUMERS_ARRAY").is_some_and(|v| v == "native"),
            // A reference that is never given back: the type lives as long as the module.
            native_type: py
                .get_type::<crate::native::NativeArray>()
                .into_ptr()
                .cast(),
            method_defs,
        })
    })?;
    // SAFETY: the type is alive, see `Types`.
    Ok(unsafe { Bound::from_borrowed_ptr(py, types.array.cast()).cast_into_unchecked() })
}

/// What Rust reads of an array, named as in NumPy's `PyArrayObject`.
///
/// The pointers stay valid while the array lives: they point into the array object itself.
#[derive(Clone, Copy)]
pub struct Fields {
    pub data: *mut c_char,
    pub nd: c_int,
    pub dimensions: *mut npy_intp,
    /// In bytes.
    pub strides: *mut npy_intp,
    /// Null for numers' own arrays.
    pub base: *mut PyObject,
    pub descr: *mut PyArray_Descr,
    /// NumPy's `NPY_ARRAY_*` flags.
    pub flags: c_int,
}

/// The fields of `obj` if it is exactly a numers array, an `Array` or a `numpy.ndarray`, not
/// another subclass.
pub unsafe fn fields(t: &Types, obj: *mut PyObject) -> Option<Fields> {
    unsafe {
        let ty = ffi::Py_TYPE(obj);
        if ty == t.native_type {
            return crate::native::fields_of(obj);
        }
        if ty != t.array && ty != t.ndarray {
            return None;
        }
        let f = &(*obj.cast::<PyArrayObject>()).fields;
        Some(Fields {
            data: f.data,
            nd: f.nd,
            dimensions: f.dimensions,
            strides: f.strides,
            base: f.base,
            descr: f.descr,
            flags: f.flags,
        })
    }
}

/// [`fields`] of an array known to be one: a numers array, or one of NumPy's.
///
/// # Safety
/// Attached to Python; `obj` is an alive array.
pub unsafe fn of(obj: *mut PyObject) -> Fields {
    unsafe {
        let t = types(Python::assume_attached());
        fields(t, obj).unwrap_or_else(|| {
            let f = &(*obj.cast::<PyArrayObject>()).fields;
            Fields {
                data: f.data,
                nd: f.nd,
                dimensions: f.dimensions,
                strides: f.strides,
                base: f.base,
                descr: f.descr,
                flags: f.flags,
            }
        })
    }
}

/// Turns a `numpy.ndarray` that nobody else can see yet into an `Array`, in place.
///
/// An object with other references is left alone: it is an `out=` argument or something cached.
/// So are 0-d arrays: Rust has nothing to speed up there, and `numpy.std` fails for them, because
/// NumPy does not pass `out=...` on to `__array_ufunc__`.
pub unsafe fn adopt(t: &Types, obj: *mut PyObject) -> *mut PyObject {
    unsafe { adopt_if(t, obj, 1) }
}

unsafe fn adopt_if(t: &Types, obj: *mut PyObject, max_refs: ffi::Py_ssize_t) -> *mut PyObject {
    unsafe {
        if !t.native
            && !obj.is_null()
            && ffi::Py_TYPE(obj) == t.ndarray
            && ffi::Py_REFCNT(obj) <= max_refs
            && (*obj.cast::<PyArrayObject>()).fields.nd > 0
        {
            // SAFETY: both types have the same layout and allocator. Instances of heap types own a
            // reference to their type, and the deallocator of `Array` gives it back.
            ffi::Py_INCREF(t.array.cast());
            (*obj).ob_type = t.array;
        }
        obj
    }
}

/// Adopts the array, or the arrays directly inside a new tuple or list.
pub unsafe fn adopt_all(t: &Types, obj: *mut PyObject) {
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

/// A new reference to `obj`, as a plain `numpy.ndarray` if it is an `Array`.
pub unsafe fn plain(py: Python<'_>, t: &Types, obj: *mut PyObject) -> *mut PyObject {
    unsafe {
        if ffi::Py_TYPE(obj) == t.array {
            PY_ARRAY_API.PyArray_View(py, obj.cast(), null_mut(), t.ndarray)
        } else if ffi::Py_TYPE(obj) == t.native_type {
            let view = crate::native::numpy_of(py, obj);
            ffi::Py_XINCREF(view);
            view
        } else {
            ffi::Py_INCREF(obj);
            obj
        }
    }
}

/// `__array_wrap__(arr, context=None, return_scalar=False)`: how NumPy hands us its results.
///
/// The inherited one returns 0-d arrays where `ndarray` returns scalars.
unsafe extern "C" fn array_wrap(_self: *mut PyObject, args: *mut PyObject) -> *mut PyObject {
    unsafe {
        let py = Python::assume_attached();
        let t = types(py);
        let (mut arr, mut context, mut scalar): (*mut PyObject, *mut PyObject, c_int) =
            (null_mut(), null_mut(), 0);
        let ok = ffi::PyArg_ParseTuple(
            args,
            c"O!|Op:__array_wrap__".as_ptr(),
            t.ndarray,
            &mut arr,
            &mut context,
            &mut scalar,
        );
        if ok == 0 {
            return null_mut();
        }
        if scalar != 0 && (*arr.cast::<PyArrayObject>()).fields.nd == 0 {
            ffi::Py_INCREF(arr); // PyArray_Return steals it
            return PY_ARRAY_API.PyArray_Return(py, arr.cast());
        }
        // NumPy's C code passes all three arguments and holds two references to its new array,
        // `args` holds the third. Python code passes only `arr`, which may be anyone's.
        if ffi::PyTuple_Size(args) == 3 {
            adopt_if(t, arr, 3);
        }
        if ffi::Py_TYPE(arr) != t.ndarray {
            ffi::Py_INCREF(arr);
            return arr;
        }
        PY_ARRAY_API.PyArray_View(py, arr.cast(), null_mut(), t.array)
    }
}
