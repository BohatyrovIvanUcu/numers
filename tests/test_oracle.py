"""Ported functions must behave exactly like NumPy."""

import warnings

import numpy
import pytest
from hypothesis import given, settings, strategies as st
from hypothesis.extra import numpy as hnp

import rumpy
from functions import NUMBERS, PORTED
from rumpy._rumpy import _ran_in_rust


def outcome(f, args):
    """The result, or the error, plus the warnings."""
    with warnings.catch_warnings(record=True) as log:
        warnings.simplefilter("always")
        try:
            r = f(*args)
        except Exception as e:
            r = (type(e), str(e))
    return r, [(w.category, str(w.message)) for w in log]


def check(f, args):
    want, want_log = outcome(f, args)
    ours = [a.view(rumpy.Array) if type(a) is numpy.ndarray else a for a in args]
    got, got_log = outcome(f, ours)
    assert got_log == want_log
    if not isinstance(want, numpy.ndarray):
        assert type(got) is type(want)
        numpy.testing.assert_equal(got, want)
        return
    assert type(got) is rumpy.Array
    assert (got.dtype, got.dtype.char, got.shape) == (want.dtype, want.dtype.char, want.shape)
    assert str(got.flags) == str(want.flags)
    assert [s for s, n in zip(got.strides, got.shape) if n > 1] == [s for s, n in zip(want.strides, want.shape) if n > 1]
    if want.dtype == object:
        assert repr(got) == repr(want)
    else:
        numpy.testing.assert_array_equal(numpy.asarray(got), want, strict=True)
    if want.dtype.kind == "f":
        numpy.testing.assert_array_equal(numpy.signbit(got), numpy.signbit(want))


@st.composite
def layouts(draw, dtype, shape):
    """An array of this shape, reached through some transposition, step or flip."""
    perm = draw(st.permutations(range(len(shape))))
    steps = [draw(st.sampled_from([1, 1, 2, -1])) for _ in shape]
    inner = [0] * len(shape)
    for i, p in enumerate(perm):
        inner[i] = shape[p] * abs(steps[p])
    a = draw(hnp.arrays(dtype, tuple(inner)))
    return a.transpose(numpy.argsort(perm))[tuple(slice(None, None, s) for s in steps)]


@pytest.mark.parametrize("name", PORTED)
@settings(max_examples=1500, deadline=None)
@given(data=st.data())
def test_arrays(name, data):
    f, n, dtypes = PORTED[name]
    dtype = data.draw(st.sampled_from(dtypes))
    shapes = data.draw(hnp.mutually_broadcastable_shapes(num_shapes=n, max_dims=4, min_side=0, max_side=4)).input_shapes
    check(f, [data.draw(layouts(dtype, s)) for s in shapes])


SCALARS = [0, 1, -1, 255, 300, 2**31, 2**53 + 1, 2**63, 2**70, 1.5, -0.0, 1e-46, 1e300, float("inf"), float("nan"),
           True, 1j, None, "x", [1, 2, 3], numpy.float64(1.5), numpy.float32(1.5), numpy.int8(3)]


@pytest.mark.parametrize("name", [k for k, v in PORTED.items() if v[1] == 2])
@pytest.mark.parametrize("dtype", ["?", "b", "h", "i", "l", "B", "L", "e", "f", "d", "D", ">f8", "O", "M8[s]"])
@pytest.mark.parametrize("scalar", SCALARS, ids=repr)
def test_scalars_and_fallback(name, dtype, scalar):
    f = PORTED[name][0]
    a = numpy.array([0, 1, 100], dtype=dtype)
    check(f, [a, scalar])
    check(f, [scalar, a])


@pytest.mark.parametrize("name", [k for k, v in PORTED.items() if v[1] == 2])
def test_odd_arrays(name):
    f = PORTED[name][0]
    d = numpy.arange(3.0)
    record = numpy.zeros(3, dtype=[("x", "i1"), ("y", "f8")])
    for pair in [(d, d.astype("f")), (d, numpy.arange(4.0)), (d, numpy.array(1.0)), (numpy.array(1.0), numpy.array(2.0)),
                 (record["y"], d), (numpy.zeros((1,) * 9), d), (numpy.zeros((0, 3)), d),
                 (numpy.array([2, 0, 1], "u1").view("?"), numpy.zeros(3, "?"))]:
        check(f, pair)
        check(f, pair[::-1])


@pytest.mark.parametrize("dtype", NUMBERS)
def test_runs_in_rust(dtype):
    a = numpy.ones((3, 4), dtype)
    assert _ran_in_rust(a, a)
    assert _ran_in_rust(a.T, a.T) and _ran_in_rust(a[::-1, ::2], a[0, :2])
    if dtype != "?":
        assert _ran_in_rust(a, 1) and _ran_in_rust(1, a)
    assert not _ran_in_rust(a, a.astype("D"))


def test_big_array_matches():
    a = numpy.random.default_rng(0).random(300_001)
    check(PORTED["ndarray.__add__"][0], [a, a[::-1]])
