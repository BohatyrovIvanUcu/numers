"""numpy.where and numpy.clip."""

import sys

import numpy
import pytest
from hypothesis import given, settings, strategies as st
from hypothesis.extra import numpy as hnp

import numers
from functions import NUMBERS
from test_oracle import check, layouts

SCALARS = [0, 1, -1, 300, 2**40, 2**70, 0.5, -0.0, float("nan"), float("inf"), 1e300, True, None, 1j, "x", numpy.float32(1.5),
           numpy.int8(3), numpy.uint64(3), numpy.array(2), [1, 2, 3]]


def where(c, x, y):
    ours = any(type(a) is numers.Array for a in (c, x, y))
    return (numers if ours else numpy).where(c, x, y)


def clip_method(a, low, high):
    return a.clip(low, high)


@pytest.mark.parametrize("f", [where, numpy.clip, clip_method])
@settings(max_examples=600, deadline=None)
@given(data=st.data())
def test_layouts_and_types(f, data):
    shapes = data.draw(hnp.mutually_broadcastable_shapes(num_shapes=3, max_dims=4, min_side=0, max_side=4)).input_shapes
    first = "?" if f is where and data.draw(st.booleans()) else data.draw(st.sampled_from(NUMBERS))
    rest = [data.draw(st.sampled_from(NUMBERS))] * 2 if data.draw(st.booleans()) else [data.draw(st.sampled_from(NUMBERS)) for _ in "xy"]
    check(f, [data.draw(layouts(d, s)) for d, s in zip([first, *rest], shapes)], zero_signs=f is where)


@pytest.mark.parametrize("f", [where, numpy.clip, clip_method])
def test_scalars(f):
    for dtype in [*NUMBERS, "e", "D", ">f8", "O", "M8[s]"]:
        a = numpy.array([0, 1, 100], dtype)
        for s in SCALARS:
            for t in SCALARS:
                if f is where:
                    check(f, [numpy.array([True, False, True]), s, t])
                    check(f, [a, s, t])
                    check(f, [numpy.array([True, False, True]), a, t])
                    check(f, [s, a, t])
                else:
                    check(f, [a, s, t], zero_signs=False)


def test_nan_and_empty_ranges():
    a = numpy.array([1.0, float("nan"), -3.0, 5.0])
    for low, high in [(0, 2), (2, 0), (float("nan"), 1), (0, float("nan")), (None, 2), (2, None), (None, None), (a, 2.0), (0.0, a[::-1])]:
        check(numpy.clip, [a, low, high])


def test_keywords_and_other_forms():
    a = numers.arange(5.0)
    out = numers.empty(5)
    assert numers.clip(a, 1, 3, out=out) is out and out.tolist() == [1, 1, 2, 3, 3]
    assert a.clip(min=2).tolist() == [2, 2, 2, 3, 4] and numers.clip(a, max=1).tolist() == [0, 1, 1, 1, 1]
    (i,) = numers.where(a > 2)
    assert type(i) is numers.Array and i.tolist() == [3, 4]
    with pytest.raises(TypeError):
        numers.where(condition=a, x=1, y=2)
    with pytest.raises(ValueError):
        numers.where(a, 1)
    masked = numers.ma.where(numpy.ma.array([True, False], mask=[0, 1]), 1, 2)
    assert type(masked) is numpy.ma.MaskedArray


def test_big():
    rng = numpy.random.default_rng(0)
    a, b = rng.random(100_000), rng.random(100_000)
    check(where, [a > b, a, b])
    check(numpy.clip, [a, 0.2, 0.7])
    check(numpy.clip, [a, b, 0.7])


def test_results_are_not_leaked():
    a, c = numers.arange(3.0), numers.array([True, False, True])
    before = sys.getrefcount(a)
    for _ in range(100):
        numers.where(c, a, 0), a.clip(0, 1), a.sum(), a.max(0, keepdims=True)
    assert sys.getrefcount(a) == before
