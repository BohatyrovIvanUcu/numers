"""NumPy, being ported to Rust. Use it as ``import numers as np``.

Functions that are not ported yet run in NumPy. Arrays are ``numers.Array``, a subclass of
``numpy.ndarray``, so every library that takes NumPy arrays takes them too.
"""

import functools as _functools
import importlib as _importlib
import importlib.abc as _abc
import importlib.util as _util
import sys as _sys
import types as _types

import numpy as _np

from ._numers import Function as _Function, native as _NATIVE

if _NATIVE:  # NUMERS_ARRAY=native: numers' own array, which replaces the subclass in 0.2.0
    from ._numers import NativeArray as Array, _from_numpy as _ours, _to_numpy as _theirs
else:
    from ._numers import Array

    def _ours(x):
        return x.view(Array) if type(x) is _np.ndarray and x.ndim else x

    def _theirs(x):
        return x

__all__ = list(_np.__all__)

_FUNCTIONS = (_types.FunctionType, _types.BuiltinFunctionType, type(_np.mean), type(_np.random.rand))


def _export(module, name):
    """Finds ``name`` in the NumPy twin of ``module`` and keeps it there for the next time."""
    value = getattr(_np if module is _sys.modules[__name__] else _importlib.import_module(_twin(module.__name__)), name)
    if name.startswith("_"):
        return value
    if isinstance(value, _types.ModuleType) and value.__name__ == f"{_twin(module.__name__)}.{name}":
        return _importlib.import_module(f"{module.__name__}.{name}")
    if isinstance(value, _FUNCTIONS):
        doc, value = value.__doc__, _Function(value, name, value is _np.array)
        value.__module__, value.__name__, value.__qualname__, value.__doc__ = module.__name__, name, name, doc
        setattr(module, name, value)
    return value


def _twin(name):
    return "numpy" + name[len(__name__):]


def _attach(module):
    module.__getattr__ = lambda name: _export(module, name)
    module.__dir__ = lambda: sorted({*module.__dict__, *dir(_importlib.import_module(_twin(module.__name__)))})


class _Submodules(_abc.MetaPathFinder, _abc.Loader):
    """Makes ``numers.linalg`` and every other ``numpy.x`` importable as ``numers.x``."""

    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith(__name__ + ".") and _util.find_spec(_twin(fullname)):
            return _util.spec_from_loader(fullname, self, is_package=True)

    def exec_module(self, module):
        twin = _importlib.import_module(_twin(module.__name__))
        module.__doc__ = twin.__doc__
        if hasattr(twin, "__all__"):
            module.__all__ = list(twin.__all__)
        _attach(module)


_plain_asarray = _Function(_np.asarray, "asarray")


@_functools.wraps(_np.asarray)
def asarray(a, *args, **kwargs):
    if _NATIVE:
        return _plain_asarray(a, *args, **kwargs)  # gives back `a` itself if nothing changes
    if type(a) is Array:
        return _np.asanyarray(a, *args, **kwargs)  # comes back as itself if nothing changes
    result = _plain_asarray(a, *args, **kwargs)
    return a.view(Array) if result is a and a.ndim else result


asarray.__module__ = __name__


def _reduce_ex(self, protocol):
    # NumPy pickles the data of subclasses in band, which copies it. Let it see a plain array.
    func, args, *state = self.view(_np.ndarray).__reduce_ex__(protocol)
    if state:
        return _np.ndarray.__reduce_ex__(self, protocol)
    return _rebuild, (func, *args)


def _rebuild(func, *args):
    return _Function(func, "")(*args)


if _NATIVE:
    from . import native as _methods  # noqa: F401  the methods of ndarray, on numers.native.Array
else:
    Array.__reduce_ex__ = _reduce_ex


_attach(_sys.modules[__name__])
_sys.meta_path.append(_Submodules())
