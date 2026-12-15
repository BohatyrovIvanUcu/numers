"""``numpy.random``, whose generators give ``numers.Array``, so the arrays they make run in Rust."""

import functools as _functools
import sys as _sys

import numpy as _np

from . import Array as _Array, _attach


def _arrays(cls):
    """A subclass of the NumPy generator ``cls`` whose methods give ``numers.Array`` for arrays."""

    def wrap(method):
        @_functools.wraps(method)
        def call(self, *args, **kwargs):
            result = method(self, *args, **kwargs)
            return result.view(_Array) if type(result) is _np.ndarray and result.ndim else result

        return call

    methods = {name: wrap(getattr(cls, name)) for name in dir(cls) if not name.startswith("_") and callable(getattr(cls, name))}
    return type(cls.__name__, (cls,), {**methods, "__module__": __name__, "__doc__": cls.__doc__})


Generator = _arrays(_np.random.Generator)
RandomState = _arrays(_np.random.RandomState)


@_functools.wraps(_np.random.default_rng)
def default_rng(seed=None):
    if isinstance(seed, Generator):
        return seed
    if isinstance(seed, _np.random.Generator):
        seed = seed.bit_generator  # shares its state, as NumPy returns the same generator
    return Generator(seed if isinstance(seed, _np.random.BitGenerator) else _np.random.PCG64(seed))


default_rng.__module__ = __name__

_attach(_sys.modules[__name__])
