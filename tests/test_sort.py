"""Sorting, searching, picking and counting."""

import sys

import numpy
import pytest
from hypothesis import given, settings, strategies as st
from hypothesis.extra import numpy as hnp

import numers
from functions import FLOATS, INTS, NUMBERS
from test_oracle import layouts, ours, outcome

BIG = 70  # long enough for every algorithm that NumPy has


def same(got, want, flags=True, zero_signs=False):
    """Results, or tuples of them, are equal and have the same types."""
    if isinstance(want, tuple):
        assert len(got) == len(want) and type(got) is type(want), (got, want)
        for g, w in zip(got, want):
            same(g, w, flags, zero_signs)
        return
    if not isinstance(want, numpy.ndarray):
        assert type(got) is type(want), (got, want)
        if not isinstance(want, numpy.generic):  # from an object array: maybe range(10**10)
            assert got is want or repr(got) == repr(want), (got, want)
            return
        numpy.testing.assert_equal(got, want)
        return
    assert type(got) is (numers.Array if want.ndim or numers._NATIVE else numpy.ndarray)  # native 0-d: numers' own
    assert got.dtype.char == want.dtype.char
    if flags:
        assert str(got.flags) == str(want.flags)
    if want.dtype == object:  # NaN in an object array is not equal to itself
        assert repr(numpy.asarray(got)) == repr(want)
        return
    numpy.testing.assert_array_equal(numpy.asarray(got), want, strict=True)


def check(f, *args, **options):
    """``f(np, *args)`` is the same with both libraries, also the warnings and errors."""
    (want, want_log), (got, got_log) = outcome(f, [numpy, *args]), outcome(f, [numers, *[ours(a) for a in args]])
    assert got_log == want_log, (got, want)
    same(got, want, **options)


@st.composite
def arrays(draw, dtypes=NUMBERS, min_dims=1, min_side=0):
    """Any layout, few different numbers, sometimes long rows."""
    dtype = draw(st.sampled_from(dtypes))
    if draw(st.booleans()):
        shape = draw(st.sampled_from([(BIG,), (2, BIG), (BIG, 2)][min_dims > 1:]))
        seed = draw(st.integers(0, 2**32))
        a = numpy.random.default_rng(seed).integers(-9, 9, shape).astype(dtype)
        return a.T if draw(st.booleans()) else a[::-1]
    shape = draw(hnp.array_shapes(min_dims=min_dims, max_dims=4, min_side=max(min_side, 1), max_side=5))
    if min_side == 0 and draw(st.integers(0, 9)) == 0:
        shape = (0, *shape[1:])
    return draw(layouts(dtype, shape))


def axes(data, a, none=True):
    return data.draw(st.sampled_from([*range(-a.ndim, a.ndim), *[None] * none]))


@settings(max_examples=600, deadline=None)
@given(data=st.data())
def test_sort(data):
    a = data.draw(arrays())
    axis = axes(data, a)
    kind = data.draw(st.sampled_from([None, "quicksort", "stable", "heapsort", "mergesort"]))
    check(lambda np, a: np.sort(a, axis=axis, kind=kind), a)
    check(lambda np, a: np.sort(a), a)

    def method(np, a):
        b = a.copy(order="K")
        return b.sort(axis=axis, kind=kind), b

    check(method, a)
    # Equal elements may come in any order, except with a stable kind.
    check(lambda np, a: np.argsort(a, axis=axis, kind="stable"), a)
    check(lambda np, a: a.argsort(axis, stable=True), a)
    default = numers.argsort(ours(a), axis=axis)
    numpy.testing.assert_array_equal(default, numpy.argsort(a, axis=axis, kind="stable"), strict=True)


@settings(max_examples=400, deadline=None)
@given(data=st.data())
def test_partition(data):
    a = data.draw(arrays())
    axis = axes(data, a)
    n = a.size if axis is None else a.shape[axis]
    if n == 0:
        return check(lambda np, a: np.partition(a, 0, axis), a)
    kth = data.draw(st.one_of(st.integers(-n, n - 1), st.lists(st.integers(-n, n - 1), min_size=1, max_size=3)))
    want = numpy.sort(a, axis=axis)
    flat = a.ravel() if axis is None else a
    inplace = ours(a.copy())
    if axis is not None:
        assert inplace.partition(kth, axis) is None
    results = [numers.partition(ours(a), kth, axis), numpy.take_along_axis(flat, numpy.asarray(numers.argpartition(ours(a), kth, axis)), axis or 0)
               if axis is None else numpy.take_along_axis(a, numpy.asarray(ours(a).argpartition(kth, axis)), axis)]
    for got in [*results, inplace][: 2 if axis is None else 3]:
        got, along = numpy.asarray(got), axis or 0
        numpy.testing.assert_array_equal(numpy.sort(got, axis=along), want, strict=True)
        for k in numpy.atleast_1d(kth) % n:
            middle = got.take([k], along)
            numpy.testing.assert_array_equal(middle, want.take([k], along))
            before, after = numpy.split(got, [k], along)
            assert not (before > middle).any() and not (after < middle).any()


@settings(max_examples=600, deadline=None)
@given(data=st.data())
def test_running_totals(data):
    a = data.draw(arrays())
    axis = axes(data, a)
    check(lambda np, a: np.cumsum(a, axis=axis), a)
    check(lambda np, a: a.cumsum(axis), a)
    check(lambda np, a: a.cumprod(axis), a)
    check(lambda np, a: np.cumprod(a, axis), a)


def test_running_totals_options():
    a = numpy.arange(6.0).reshape(2, 3)
    for dtype in (None, float, "f", "d", int, numpy.float64, numpy.dtype("d")):
        check(lambda np, a: np.cumsum(a, 1, dtype), a)
    check(lambda np, a: np.cumsum(a, 0, None, np.zeros((2, 3))), a)
    check(lambda np, a: np.cumprod(a), numpy.full(9, 1e100))
    check(lambda np, a: np.cumsum(a), numpy.array([numpy.inf, -numpy.inf, 1]))
    for axis in (2, -3, 1.5, (0,)):
        check(lambda np, a: np.cumsum(a, axis), a)
    with numpy.errstate(all="raise"):
        check(lambda np, a: a.cumprod(), numpy.full(9, 1e100))


@settings(max_examples=600, deadline=None)
@given(data=st.data())
def test_searchsorted(data):
    a, v = data.draw(arrays()), data.draw(arrays())
    a = a.ravel()
    side = data.draw(st.sampled_from(["left", "right"]))
    if data.draw(st.integers(0, 3)):
        a = numpy.sort(a)
    step = data.draw(st.sampled_from([1, 2]))
    check(lambda np, a, v: np.searchsorted(a[::step], v, side=side), a, v)
    for scalar in (3, 2.5, True, numpy.int8(3), numpy.float32(0.1), 2**53 + 1, 2**70, float("nan"), -1, numpy.array(2), [1, 2], "x"):
        check(lambda np, a: a.searchsorted(scalar, side), a)


def test_searchsorted_options():
    a = numpy.array([3.0, 1.0, 2.0])
    check(lambda np, a: np.searchsorted(a, 2.0, sorter=np.argsort(a)), a)
    check(lambda np, a: np.searchsorted(a, 2.0, "wrong"), a)
    check(lambda np, a: np.searchsorted(a.reshape(3, 1), 2.0), a)
    check(lambda np, a: np.digitize(a, np.array([1.5, 2.5])), a)


@settings(max_examples=600, deadline=None)
@given(data=st.data())
def test_median_and_quantiles(data):
    a = data.draw(arrays())
    axis = axes(data, a)
    q = data.draw(st.sampled_from([0, 100, 50, 25.0, 99.9, 100 / 3, [25, 50, 75], (10.0, 0.5), [50], []]))
    check(lambda np, a: np.median(a, axis=axis), a)
    check(lambda np, a: np.percentile(a, q, axis), a)
    parts = q / 100 if isinstance(q, (int, float)) else [x / 100 for x in q]
    check(lambda np, a: np.quantile(a, parts, axis=axis), a)


def test_quantile_options():
    a = numpy.array([[1.0, 5.0, 2.0], [9.0, numpy.nan, 3.0]])
    for q in (-1, 101, 50, numpy.float32(50), numpy.array(50.0), numpy.array([1.0, 2.0]), [[1.0]], True, "x", float("nan")):
        for dtype in "dfl":
            b = numpy.arange(7).astype(dtype)
            check(lambda np, a: np.percentile(a, q), b)
            check(lambda np, a: np.quantile(a, q), b)
    for q in (0, 1, [0, 1], 0.5, [0.5, 1]):
        check(lambda np, a: np.quantile(a, q), numpy.arange(7))
    for options in [{"method": "lower"}, {"method": "linear"}, {"keepdims": True}, {"axis": (0, 1)}, {"overwrite_input": True}, {"axis": 5}]:
        check(lambda np, a: np.percentile(a.copy(), 30.0, **options), a)
    check(lambda np, a: np.median(a.copy(), keepdims=True), a)
    check(lambda np, a: np.median(a, axis=1), a)
    check(lambda np, a: np.percentile(a, 50.0), numpy.array([1.0, numpy.inf, -numpy.inf]))
    check(lambda np, a: np.median(a), numpy.array([1e308, 1.5e308]))


@settings(max_examples=400, deadline=None)
@given(data=st.data())
def test_unique(data):
    a = data.draw(arrays())
    flags = {f"return_{name}": data.draw(st.booleans()) for name in ("index", "inverse", "counts")}
    check(lambda np, a: np.unique(a, **flags), a, flags=False)
    check(lambda np, a: np.unique(a), a, flags=False)


def test_unique_options():
    a = numpy.array([[1.0, numpy.nan], [1.0, numpy.nan], [0.0, 3.0]])
    for options in [{"axis": 0}, {"axis": 1, "return_counts": True}, {"equal_nan": False}, {"axis": None}]:
        check(lambda np, a: np.unique(a, **options), a, flags=False)
    check(lambda np, a: np.unique_counts(a), a, flags=False)
    check(lambda np, a: np.sort(np.unique_values(a)), a, flags=False)


INDICES = [0, -1, [0, 1], [1, 1, 0], [], [0, -1], (0, 1), [True, False], [0, 9], [-9], 1.5, [1.0], "x", None, numpy.int64(1),
           numpy.array([1, 0]), numpy.array([[0, 1], [1, 0]]), numpy.array([0, 1], "u1"), numpy.array([0, 1], "Q"),
           numpy.array([], int), numpy.array([5]), numpy.array(1), numpy.array([1.0]), numpy.array([-1, 0], "b")]


@settings(max_examples=300, deadline=None)
@given(data=st.data())
def test_take(data):
    a = data.draw(arrays())
    axis = axes(data, a)
    for i in INDICES:
        check(lambda np, a: np.take(a, i, axis=axis), a)
        check(lambda np, a: a.take(i, axis), a)
    check(lambda np, a: a.take([9, -9], axis, mode="clip"), a)


@settings(max_examples=400, deadline=None)
@given(data=st.data())
def test_indexing(data):
    a = data.draw(arrays([*NUMBERS, "e", "D", "O"]))
    for i in INDICES:
        check(lambda np, a: a[i], a)
    for i in (slice(None), slice(None, None, -1), ..., (0, ...), (..., [0, 0]), (slice(None), None), ()):
        check(lambda np, a: a[i], a)
    covered = data.draw(st.integers(1, a.ndim))
    mask = data.draw(layouts("?", a.shape[:covered]))
    check(lambda np, a, m: a[m], a, mask)
    check(lambda np, a, m: a[m, ...], a, mask)
    check(lambda np, a, m: a[m], a, numpy.ones(7, "?"))


VALUES = [0, 1, -1, 300, 2**40, 2**70, 1.5, 1e300, float("nan"), True, None, 1j, "x", numpy.float32(1.5), numpy.int8(3), numpy.int64(3),
          numpy.array(2), [1, 2, 3], numpy.array([1]), numpy.zeros((0,))]


@settings(max_examples=300, deadline=None)
@given(data=st.data())
def test_assignment(data):
    a = data.draw(arrays())
    mask = data.draw(layouts("?", a.shape[: data.draw(st.integers(1, a.ndim))]))

    def assign(key, value):
        def f(np, a, m):
            b = a.copy(order="K")
            b[m if key is None else key] = value
            return b
        return f

    for value in VALUES:
        check(assign(None, value), a, mask, flags=False)
    for key in (0, [0, 1], [], ..., slice(1, None), numpy.array([0, 0]), numpy.ones(9, "?")):
        check(assign(key, 1), a, mask, flags=False)


def test_assignment_to_itself_and_errors():
    a = ours(numpy.array([True, False, True, True]))
    a[a] = False
    assert a.tolist() == [False] * 4
    a = ours(numpy.array([True, False, True, True]))
    want = numpy.array([True, False, True, True])
    a[:-1][a[1:]], want[:-1][want[1:]] = False, False
    assert a.tolist() == want.tolist()
    frozen = ours(numpy.arange(3))
    frozen.flags.writeable = False
    with pytest.raises(ValueError):
        frozen[frozen > 1] = 0
    with pytest.raises(ValueError):
        frozen.sort()
    with pytest.raises(ValueError):
        del a[a]


@settings(max_examples=400, deadline=None)
@given(data=st.data())
def test_nonzero(data):
    a = data.draw(arrays())
    check(lambda np, a: np.nonzero(a), a, flags=False)
    check(lambda np, a: a.nonzero(), a, flags=False)
    check(lambda np, a: np.flatnonzero(a), a, flags=False)
    check(lambda np, a: np.count_nonzero(a), a)
    check(lambda np, a: np.count_nonzero(a, axis=0), a)
    check(lambda np, a: np.argwhere(a), a, flags=False)


@settings(max_examples=400, deadline=None)
@given(data=st.data())
def test_bincount(data):
    a = abs(data.draw(arrays()).ravel().astype("f8")) % 50
    a = numpy.nan_to_num(a).astype(data.draw(st.sampled_from([*INTS, "?"])))
    least = data.draw(st.sampled_from([0, 5, 100]))
    check(lambda np, a: np.bincount(a, minlength=least), a)
    check(lambda np, a, w: np.bincount(a, w, least), a, numpy.linspace(0, 1, len(a)))
    check(lambda np, a, w: np.bincount(a, w, least), a, numpy.arange(len(a)))


def test_bincount_errors():
    for a in ([-1, 2], [1.5], [[1]], [], 3):
        check(lambda np, a: np.bincount(a), numpy.array(a))
    a = numpy.arange(3)
    for options in [{"minlength": -1}, {"minlength": None}, {"weights": [1, 2]}, {"weights": numpy.ones(2)}, {"weights": [1, 2, 3]}]:
        check(lambda np, a: np.bincount(a, **options), a)


@settings(max_examples=600, deadline=None)
@given(data=st.data())
def test_histogram(data):
    a = data.draw(arrays())
    if a.dtype.kind == "f":
        a = numpy.where(abs(a) < 1e30, a, 1)
    bins = data.draw(st.sampled_from([1, 2, 3, 7, 10, 100]))
    limits = data.draw(st.sampled_from([None, (0, 1), (-3.5, 4), (0.1, 0.7), (2, 2), (5, 1), (0, float("nan"))]))
    check(lambda np, a: np.histogram(a, bins, limits), a)
    check(lambda np, a: np.histogram(a), a)


def test_histogram_options():
    a = numpy.random.default_rng(0).normal(size=1000)
    for options in [{"bins": "auto"}, {"bins": [0, 1, 3]}, {"density": True}, {"weights": a}, {"bins": 0}, {"bins": 2.5}, {"bins": 1000}]:
        for dtype in "fd":
            check(lambda np, a: np.histogram(a, **options), a.astype(dtype))
    check(lambda np, a: np.histogram(a), numpy.array([2**53, 2**53 + 1, 2**60]))
    check(lambda np, a: np.histogram(a), numpy.array([1.0, numpy.nan]))
    check(lambda np, a: np.histogram(a, 5, (0, 1)), numpy.array([0.5, numpy.nan, 0.1]))


def test_runs_in_rust():
    for dtype in NUMBERS:
        a = ours(numpy.ones((4, 5), dtype))
        for name, args in {"sort": [], "argsort": [], "partition": [2], "argpartition": [2], "cumsum": [], "cumprod": [1], "median": [],
                           "unique": [], "take": [[0, 1]], "nonzero": [], "flatnonzero": [], "count_nonzero": []}.items():
            assert getattr(numers, name)._in_rust(a, *args), (name, dtype)
        assert numers.searchsorted._in_rust(a[0], a) and numers.unique._in_rust(a, return_counts=True)
        if dtype != "?":
            assert numers.percentile._in_rust(a, 30) and numers.quantile._in_rust(a, [0.5], axis=1)
            # NumPy's histogram has a mistake of its own for a 32-bit `long` (Windows).
            assert numers.histogram._in_rust(a) or numpy.dtype(dtype) == numpy.dtype("l") == numpy.dtype("i")
        if dtype in "?bhilqBHIL"[:9]:
            assert numers.bincount._in_rust(a[0])
    assert not numers.sort._in_rust(a, descending=True) and not numers.sort._in_rust(ours(numpy.ones(3)), kind="stable")


def test_big():
    rng = numpy.random.default_rng(0)
    for a in (rng.random(100_000), rng.integers(0, 1000, 100_000), rng.random(100_000).astype("f"), rng.integers(0, 99, 100_000, "u1")):
        for f in [lambda np, a: np.sort(a), lambda np, a: np.argsort(a, kind="stable"), lambda np, a: np.cumsum(a),
                  lambda np, a: np.median(a), lambda np, a: np.percentile(a, [1, 50.0, 99]), lambda np, a: np.histogram(a, 50),
                  lambda np, a: a[a > a.mean()], lambda np, a: np.searchsorted(np.sort(a), a), lambda np, a: a[np.argsort(a, stable=True)]]:
            check(f, a)
        check(lambda np, a: np.unique(a, True, True, True), a, flags=False)
        check(lambda np, a: np.nonzero(a > a.mean()), a, flags=False)


def test_nothing_leaks():
    a = numers.arange(6.0)
    i, m = numers.array([1, 2]), a > 2
    before = [sys.getrefcount(x) for x in (a, i, m, None)]
    for _ in range(1000):
        a.sort(), numers.sort(a), a[i], a[m], numers.histogram(a), numers.unique(a, True, True), a.nonzero(), a.take(0)
        a[m] = 4
    after = [sys.getrefcount(x) for x in (a, i, m, None)]
    assert after[:3] == before[:3] and abs(after[3] - before[3]) < 100