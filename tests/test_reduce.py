"""Reductions must give what NumPy gives, for contiguous arrays to the last bit."""

import types

import numpy
import pytest
from hypothesis import given, settings, strategies as st
from hypothesis.extra import numpy as hnp

import numers
from functions import NUMBERS, REDUCTIONS
from numers._numers import _reduces_in_rust
from test_oracle import layouts, ours, outcome

UFUNCS = {"sum": "add", "prod": "multiply", "max": "maximum", "min": "minimum", "any": "logical_or", "all": "logical_and"}


def same(name, a, got, want, where, exact):
    """Type, shape, memory order and values. Not exact: the usual error bound of a sum."""
    if not isinstance(want, numpy.ndarray):
        assert type(got) is type(want), where
    else:
        assert type(got) is (numers.Array if want.ndim else numpy.ndarray), where
        assert (got.dtype.char, got.shape, str(got.flags)) == (want.dtype.char, want.shape, str(want.flags)), where
    got, want = numpy.asarray(got), numpy.asarray(want)
    if exact or want.dtype.kind != "f":
        numpy.testing.assert_array_equal(got, want, strict=True, err_msg=where)
        return
    with numpy.errstate(all="ignore"):
        x = abs(a.astype("d"))
        big = {"var": 4 * x.max(initial=0) ** 2, "std": 2 * x.max(initial=0), "prod": x.max(initial=1) ** a.size}.get(name, x.sum())
        off = abs(got.astype("d") - want) > a.size * numpy.finfo(want.dtype).eps * big
        if name == "std":  # the error of the variance grows under the root of something small
            off &= abs(got.astype("d") ** 2 - want.astype("d") ** 2) > a.size * numpy.finfo(want.dtype).eps * big**2
    assert not off.any() and (numpy.isnan(got) == numpy.isnan(want)).all(), f"{where}: {got} != {want}"


def check(name, a, exact=None, **kwargs):
    exact = (a.flags.c_contiguous or a.flags.f_contiguous) if exact is None else exact
    where = f"{name} {a!r} {kwargs}"
    calls = [lambda np, x: getattr(x, name)(**kwargs), lambda np, x: getattr(np, name)(x, **kwargs)]
    if name in UFUNCS:
        calls.append(lambda np, x: getattr(numpy, UFUNCS[name]).reduce(x, **kwargs))
    for f in calls:
        (want, want_log), (got, got_log) = outcome(f, [numpy, a]), outcome(f, [numers, ours(a)])
        assert got_log == want_log, where
        if isinstance(want, tuple):
            assert got == want, where
        else:
            same(name, a, got, want, where, exact)


@pytest.mark.parametrize("name", REDUCTIONS)
@settings(max_examples=250, deadline=None)
@given(data=st.data())
def test_layouts_and_axes(name, data):
    shape = data.draw(hnp.array_shapes(min_dims=1, max_dims=4, min_side=0, max_side=5))
    a = data.draw(layouts(data.draw(st.sampled_from(NUMBERS)), shape))
    axes = [st.none(), st.integers(-len(shape), len(shape) - 1)]
    if not name.startswith("arg"):
        axes.append(hnp.valid_tuple_axes(len(shape)))
    kwargs = {"axis": data.draw(st.one_of(axes))}
    if data.draw(st.booleans()):
        kwargs["keepdims"] = data.draw(st.booleans())
    if name in ("var", "std") and data.draw(st.booleans()):
        kwargs["ddof"] = data.draw(st.integers(0, 3))
    check(name, a, **kwargs)


@pytest.mark.parametrize("dtype", NUMBERS)
@pytest.mark.parametrize("name", REDUCTIONS)
def test_every_length(name, dtype):
    """Around the sizes where blocks, lanes and buffers start and end."""
    rng = numpy.random.default_rng(0)
    for n in [*range(1, 40), 127, 128, 129, 136, 255, 256, 257, 300, 1000, 8191, 8192, 8193, 16385, 40_001]:
        values = rng.random(2 * n) * 10.0 ** rng.integers(-3, 3, 2 * n) if dtype in "fd" else rng.integers(0, 2 if name == "prod" else 100, 2 * n)
        a = values.astype(dtype)
        if name == "prod" and dtype in "fd":
            a = a / abs(a) * (1 + a % 1 / n)
        for x in (a[:n], a[:n][::-1], a[::2]):
            check(name, x, exact=True)


@pytest.mark.parametrize("dtype", "fdbQ")
@pytest.mark.parametrize("name", REDUCTIONS)
def test_matrices(name, dtype):
    rng = numpy.random.default_rng(0)
    for shape in [(3, 200), (200, 3), (50, 50), (9000, 2), (2, 9000), (7, 6, 5), (1, 300), (300, 1)]:
        c = (rng.random(shape) * 100).astype(dtype)
        for a in (c, numpy.asfortranarray(c)):
            for axis in (None, *range(a.ndim), tuple(range(a.ndim - 1))):
                if type(axis) is not tuple or not name.startswith("arg"):
                    check(name, a, axis=axis)
                    check(name, a, axis=axis, keepdims=True)


@pytest.mark.parametrize("name", REDUCTIONS)
def test_special_values(name):
    nan, inf = float("nan"), float("inf")
    for dtype in "fd":
        for values in ([nan], [1, nan, 3, nan], [inf, -inf], [inf, 1], [-0.0], [-0.0, 0.0], [-0.0] * 9, [1e30, 1e30] * 9, [1e308] * 9,
                       [-inf] * 3, [inf] * 40, [1.0] * 50 + [nan] + [2.0] * 50, [1e-30] * 20, [0.1] * 1000):
            with numpy.errstate(all="ignore"):
                a = numpy.array(values, dtype)
            check(name, a)
            check(name, numpy.array([a, a]), axis=0)
    for dtype in "bBlQ":
        limits = numpy.iinfo(dtype)
        check(name, numpy.array([limits.max] * 3 + [limits.min] * 2, dtype))


@pytest.mark.parametrize("name", REDUCTIONS)
def test_what_numpy_does_itself(name):
    a = numpy.arange(12.0).reshape(3, 4)
    for dtype in ["e", "g", "D", ">f8", "O", "m8[s]", "M8[s]"]:
        check(name, a.astype("l").astype(dtype))
    for kwargs in [{"axis": 5}, {"axis": (0, 0)}, {"axis": numpy.int64(1)}, {"axis": True}, {"axis": 1.5}, {"axis": "x"}, {"axis": 2**70},
                   {"axis": -3}, {"axis": (0, -1)}, {"axis": ()}, {"axis": [0]}, {"keepdims": 1}, {"nonsense": 1}, {"dtype": "f"}, {"dtype": "d"},
                   {"dtype": numpy.dtype("d")}, {"where": numpy.arange(4) > 1}, {"where": True}, {"initial": 5}, {"initial": None}, {"ddof": 12},
                   {"ddof": 1.5}, {"ddof": -1}, {"axis": 0, "out": None}]:
        check(name, a, **kwargs)
    check(name, numpy.array(3.0))
    check(name, numpy.zeros((0, 3)), axis=0)
    for shape in ((), (4,)):
        axis, dtype = (0 if shape else None), getattr(a, name)().dtype
        for wrap in (ours, lambda x: x):
            out = wrap(numpy.zeros(shape, dtype))
            assert getattr(ours(a), name)(axis=axis, out=out) is out
            numpy.testing.assert_array_equal(out, getattr(a, name)(axis=axis))


@pytest.mark.parametrize("name", REDUCTIONS)
def test_runs_in_rust(name):
    for dtype in REDUCTIONS[name]:
        a = numpy.ones((3, 4, 5), dtype)
        for x in (a, a.T, a[::-1, ::2], a[:1]):
            for axis in (0, -1) if name.startswith("arg") else (None, 0, 1, -1, (0, 2), ()):
                if axis != () or name not in ("var",):
                    assert _reduces_in_rust(name, x, axis) and _reduces_in_rust(name, x, axis, keepdims=True), (dtype, axis)
        assert _reduces_in_rust(name, a[0, 0])
    # Nothing in Python may hide the C method.
    assert type(numers.Array.__dict__[name]) is types.MethodDescriptorType
    assert numers.Array.__dict__[name].__text_signature__ == getattr(numpy.ndarray, name).__text_signature__


def test_errstate():
    a = numers.full(9, 1e308)
    for f in (a.sum, a.mean, a.prod, lambda: numpy.add.reduce(a)):
        with numers.errstate(all="raise"), pytest.raises(FloatingPointError, match="overflow encountered in reduce"):
            f()
        with numers.errstate(all="ignore"):
            assert f() == float("inf")


def test_products_run_through_all_rows():
    """The zero has to come before the product overflows, or after it, exactly where NumPy meets it."""
    for zero in range(6):
        a = numpy.full((2, 6), 6.9814636e12, "f")[:, ::2]
        a[numpy.unravel_index(zero, a.shape)] = 0
        for x in (a, a.T, a[:, ::-1], a[::-1]):
            check("prod", x, exact=True)
