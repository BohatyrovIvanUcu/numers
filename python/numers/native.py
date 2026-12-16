"""``import numers.native as np``: NumPy's API on numers' own array, ``numers.native.Array``.

Its arrays are not ``numpy.ndarray``: numers owns them, or keeps the NumPy array it took them
from. NumPy reads them without a copy (``numpy.asarray(a)``, ``a.to_numpy()``), and whatever numers
does not do in Rust yet, NumPy does on such views, writing into the same memory. Scalars are
NumPy's, and so are arrays of types that numers does not keep yet (strings, dates, objects).

This module grows beside ``numers`` and replaces it once it can.
"""

import functools as _functools
import sys as _sys
import types as _types

import numpy as _np

from ._numers import NativeArray as Array, _wrap
from ._numers import dtype

__all__ = [n for n in _np.__all__ if n != "ndarray"] + ["Array", "ndarray"]

ndarray = Array


def _in(x, seen):
    """``x`` with numers arrays and dtypes as NumPy's, remembering which view stands for which."""
    t = type(x)
    if t is Array:
        view = x.to_numpy()
        seen[id(view)] = (view, x)
        return view
    if t is dtype:
        return x.to_numpy()
    if t is list:
        return [_in(v, seen) for v in x]
    if t is tuple:
        return tuple(_in(v, seen) for v in x)
    if t is dict:
        return {k: _in(v, seen) for k, v in x.items()}
    return x


def _out(x, seen):
    """``x`` with NumPy's arrays as numers arrays: the very same one for a view that stood for it."""
    t = type(x)
    if t is _np.ndarray:
        known = seen.get(id(x))
        return known[1] if known is not None and known[0] is x else _wrap(x)
    if t is tuple or t is list:
        return t(_out(v, seen) for v in x)
    if isinstance(x, tuple) and hasattr(x, "_fields"):  # SVDResult and the like
        return t(*(_out(v, seen) for v in x))
    if t in _PROXIED:
        return _Proxy(x)
    return x


def _call(f, args, kwargs):
    seen = {}
    return _out(f(*_in(args, seen), **_in(kwargs, seen)), seen)


def _function(f):
    @_functools.wraps(f)
    def call(*args, **kwargs):
        return _call(f, args, kwargs)

    return call


class ufunc:
    """A NumPy ufunc that takes and gives numers arrays, with ``reduce``, ``outer`` and the rest."""

    def __init__(self, f):
        self._f = f
        self.__name__ = f.__name__
        self.__doc__ = f.__doc__

    def __call__(self, *args, **kwargs):
        return _call(self._f, args, kwargs)

    def __getattr__(self, name):
        value = getattr(self._f, name)
        return _function(value) if callable(value) else value

    def __repr__(self):
        return f"<ufunc '{self.__name__}'>"


class _Proxy:
    """An object of NumPy's, such as a random generator, whose methods give numers arrays."""

    __slots__ = ("_obj",)

    def __init__(self, obj):
        object.__setattr__(self, "_obj", obj)

    def __getattr__(self, name):
        value = getattr(self._obj, name)
        return _function(value) if callable(value) and not isinstance(value, type) else value

    def __setattr__(self, name, value):
        setattr(self._obj, name, value)

    def __call__(self, *args, **kwargs):
        return _call(self._obj, args, kwargs)

    def __repr__(self):
        return repr(self._obj)


_PROXIED = {_np.random.Generator, _np.random.RandomState, _np.vectorize}


def _convert(value):
    """What ``numers.native`` has for NumPy's ``value``."""
    if value is _np.ndarray:
        return Array
    if value is _np.dtype:
        return dtype
    if isinstance(value, _np.ufunc):
        return ufunc(value)
    if isinstance(value, type) or not callable(value):
        return value
    return _function(value)


class _Namespace(_types.ModuleType):
    """``numers.native.linalg`` and the like: NumPy's submodule, converted the same way."""

    def __init__(self, name, twin):
        super().__init__(name, twin.__doc__)
        self._twin = twin
        self.__all__ = list(getattr(twin, "__all__", []))

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        value = _convert(getattr(self._twin, name))
        setattr(self, name, value)
        return value

    def __dir__(self):
        return sorted({*self.__dict__, *dir(self._twin)})


for _name in ("linalg", "fft", "random"):
    _sub = _Namespace(f"{__name__}.{_name}", getattr(_np, _name))
    _sys.modules[_sub.__name__] = _sub
    globals()[_name] = _sub


def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)
    value = _convert(getattr(_np, name))
    globals()[name] = value
    return value


def __dir__():
    return sorted({*globals(), *dir(_np)})


# Methods and dunders of ``numpy.ndarray`` that numers.native.Array has no Rust for yet: NumPy's,
# on a view of the same memory.

def _method(name):
    def call(self, *args, **kwargs):
        seen = {}
        view = _in(self, seen)
        return _out(getattr(view, name)(*_in(args, seen), **_in(kwargs, seen)), seen)

    call.__name__ = name
    return call


def _inplace(name):
    def call(self, other):
        seen = {}
        view = _in(self, seen)
        if getattr(view, name)(_in(other, seen)) is NotImplemented:
            return NotImplemented
        return self

    call.__name__ = name
    return call


def _property(name):
    def get(self):
        return _out(getattr(self.to_numpy(), name), {})

    def put(self, value):
        setattr(self.to_numpy(), name, _in(value, {}))

    writes = name in ("real", "imag", "flat")
    return property(get, put if writes else None)


_INPLACE = {f"__i{op}__" for op in "add sub mul truediv floordiv mod pow matmul and or xor lshift rshift".split()}
for _name, _value in vars(_np.ndarray).items():
    if _name in Array.__dict__:  # done in Rust
        continue
    if _name in ("__new__", "__init__", "__array_finalize__", "__array_wrap__", "__array_priority__", "__class_getitem__",
                 "__array_ufunc__", "__array_function__", "__reduce__", "__reduce_ex__", "__setstate__", "__hash__",
                 "__doc__", "__array_interface__", "__array_struct__", "__buffer__", "__release_buffer__",
                 "__sizeof__", "__init_subclass__", "__subclasshook__", "__getattribute__", "__setattr__", "__delattr__",
                 "__dir__", "__format__", "__getstate__", "__class__", "shape", "strides", "dtype", "data", "base", "ctypes"):
        continue
    if _name in _INPLACE:
        setattr(Array, _name, _inplace(_name))
    elif isinstance(_value, _types.GetSetDescriptorType) or isinstance(_value, _types.MemberDescriptorType):
        setattr(Array, _name, _property(_name))
    elif callable(_value):
        setattr(Array, _name, _method(_name))

Array.__hash__ = None


def _array_ufunc(self, uf, method, *inputs, **kwargs):
    return _call(getattr(uf, method), inputs, kwargs)


def _array_function(self, func, types, args, kwargs):
    return _call(func, args, kwargs)


def _from_numpy(a):
    return _wrap(a)


def _reduce(self):
    return _from_numpy, (self.to_numpy().copy(),)


Array.__array_ufunc__ = _array_ufunc
Array.__array_function__ = _array_function
Array.__reduce__ = _reduce
Array.__module__ = __name__
