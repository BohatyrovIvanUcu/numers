"""NumPy, being ported to Rust. Use it as ``import rumpy as np``.

Functions that are not ported yet run in NumPy. Arrays are ``rumpy.Array``, a subclass of
``numpy.ndarray``, so every library that takes NumPy arrays takes them too.
"""

import functools as _functools
import importlib as _importlib
import importlib.abc as _abc
import importlib.util as _util
import sys as _sys
import types as _types

import numpy as _np

from ._rumpy import Array, Function as _Function

__all__ = list(_np.__all__)

_FUNCTIONS = (_types.FunctionType, _types.BuiltinFunctionType, type(_np.mean), type(_np.random.rand))


def _export(module, name):
    """Finds ``name`` in the NumPy twin of ``module`` and keeps it there for the next time."""
    value = getattr(_np if module is _sys.modules[__name__] else _importlib.import_module(_twin(module.__name__)), name)
    if isinstance(value, _types.ModuleType) and value.__name__ == f"{_twin(module.__name__)}.{name}":
        return _importlib.import_module(f"{module.__name__}.{name}")
    if isinstance(value, _FUNCTIONS):
        func = value
        value = _functools.update_wrapper(_Function(func, name), func)
        value.__module__, value.__name__, value.__qualname__ = module.__name__, name, name
        setattr(module, name, value)
    return value


def _twin(name):
    return "numpy" + name[len(__name__):]


def _attach(module):
    module.__getattr__ = lambda name: _export(module, name)
    module.__dir__ = lambda: sorted({*module.__dict__, *dir(_importlib.import_module(_twin(module.__name__)))})


class _Submodules(_abc.MetaPathFinder, _abc.Loader):
    """Makes ``rumpy.linalg`` and every other ``numpy.x`` importable as ``rumpy.x``."""

    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith(__name__ + ".") and _util.find_spec(_twin(fullname)):
            return _util.spec_from_loader(fullname, self, is_package=True)

    def exec_module(self, module):
        twin = _importlib.import_module(_twin(module.__name__))
        module.__doc__ = twin.__doc__
        if hasattr(twin, "__all__"):
            module.__all__ = list(twin.__all__)
        _attach(module)


def asarray(a, *args, **kwargs):
    # An Array comes back as itself; a plain ndarray becomes an Array that shares its memory.
    result = (_np.asanyarray if type(a) is Array else _np.asarray)(a, *args, **kwargs)
    return result.view(Array) if type(result) is _np.ndarray else result


asarray.__doc__ = _np.asarray.__doc__

_attach(_sys.modules[__name__])
_sys.meta_path.append(_Submodules())
