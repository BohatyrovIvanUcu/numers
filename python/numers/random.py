"""``numpy.random``, whose generators run ``PCG64`` / ``Generator`` in Rust and give ``numers.Array``."""

import functools as _functools
import sys as _sys

import numpy as _np

from ._numers import Generator as _RustGenerator
from . import Array as _Array, _Function, _attach


def _sync_to_bg(self):
    rust = getattr(self, "_rust", None)
    if rust is not None:
        _np.random.Generator.bit_generator.__get__(self).state = rust.bit_generator.state


def _sync_from_bg(self):
    rust = getattr(self, "_rust", None)
    if rust is not None:
        st = _np.random.Generator.bit_generator.__get__(self).state
        inner = st["state"]
        rust._set_pcg64_state(inner["state"], inner["inc"], bool(st["has_uint32"]), int(st["uinteger"]))


def _rebuild_generator(bg):
    gen = Generator(bg)
    if type(bg) is _np.random.PCG64:
        st = bg.state
        inner = st["state"]
        gen._rust = _RustGenerator._from_pcg64_state(
            inner["state"], inner["inc"], bool(st["has_uint32"]), int(st["uinteger"])
        )
    return gen


def _arrays(cls):
    """A subclass of the NumPy generator ``cls`` whose methods run in Rust when available."""

    def wrap(method):
        name = method.__name__

        @_functools.wraps(method)
        def call(self, *args, **kwargs):
            rust = getattr(self, "_rust", None)
            if rust is not None and hasattr(rust, name):
                try:
                    result = getattr(rust, name)(*args, **kwargs)
                    if name == "spawn":
                        return [type(self)._from_rust(c) for c in result]
                    return result
                except TypeError:
                    _sync_to_bg(self)
                    result = method(self, *args, **kwargs)
                    _sync_from_bg(self)
                    return result.view(_Array) if type(result) is _np.ndarray and result.ndim else result
            result = method(self, *args, **kwargs)
            return result.view(_Array) if type(result) is _np.ndarray and result.ndim else result

        return call

    methods = {name: wrap(getattr(cls, name)) for name in dir(cls) if not name.startswith("_") and callable(getattr(cls, name))}
    extra = {"__module__": __name__, "__doc__": cls.__doc__}
    if cls is _np.random.Generator:

        @classmethod
        def _from_rust(subcls, rust_gen):
            bg = _np.random.PCG64()
            bg.state = rust_gen.bit_generator.state
            obj = subcls(bg)
            obj._rust = rust_gen
            return obj

        @property
        def bit_generator(self):
            _sync_to_bg(self)
            return _np.random.Generator.bit_generator.__get__(self)

        def __reduce_ex__(self, protocol):
            _sync_to_bg(self)
            return _rebuild_generator, (self.bit_generator,)

        extra.update({"_from_rust": _from_rust, "bit_generator": bit_generator, "__reduce_ex__": __reduce_ex__})

    return type(cls.__name__, (cls,), {**methods, **extra})


Generator = _arrays(_np.random.Generator)
RandomState = _arrays(_np.random.RandomState)
_rust_default_rng = _Function(_np.random.default_rng, "default_rng")


@_functools.wraps(_np.random.default_rng)
def default_rng(seed=None):
    if isinstance(seed, Generator):
        return seed
    if isinstance(seed, _np.random.Generator):
        return Generator(seed.bit_generator)
    if isinstance(seed, _np.random.BitGenerator):
        return Generator(seed)
    res = _rust_default_rng(seed)
    if isinstance(res, _RustGenerator):
        return Generator._from_rust(res)
    return Generator(res.bit_generator) if isinstance(res, _np.random.Generator) else res


default_rng.__module__ = __name__
default_rng._in_rust = _rust_default_rng._in_rust

_attach(_sys.modules[__name__])
