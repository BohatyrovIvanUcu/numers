"""Tests proving the create group (creation, math helpers, NaN reductions) runs in the core."""

import numpy
import pytest

import numers
import numers.native as nn

pytestmark = pytest.mark.skipif(not numers._NATIVE, reason="the core path runs in native mode")


def core(name, *args, **kwargs):
    """Whether numers' Rust code ran the call; in native mode a migrated function only runs in
    the core or leaves the call to NumPy."""
    return getattr(numers, name)._in_rust(*args, **kwargs)


def test_creation_runs_in_core():
    a = nn.arange(6.0).reshape(2, 3)
    v = nn.arange(3.0)
    for name, args, kwargs in [
        ("zeros", ((2, 3),), {"dtype": "int32"}),
        ("ones", ((2, 3),), {"order": "F"}),
        ("empty", (4,), {}),
        ("full", ((2, 2), 7), {}),
        ("full", (3, 1.5), {"dtype": "float32"}),
        ("zeros_like", (a,), {}),
        ("ones_like", (a.T,), {"dtype": "uint8"}),
        ("empty_like", (a,), {"shape": (4,)}),
        ("full_like", (a, 2), {}),
        ("arange", (10,), {}),
        ("arange", (0.0, 1.0, 0.25), {}),
        ("arange", (1, 10, 3), {"dtype": "float32"}),
        ("linspace", (0, 1, 5), {"retstep": True}),
        ("linspace", (-1, 1, 5), {"dtype": "int32"}),
        ("logspace", (0, 2, 3), {}),
        ("geomspace", (1, 1000, 4), {}),
        ("eye", (3,), {"k": 1}),
        ("identity", (2,), {"dtype": "int8"}),
        ("tri", (3, 4), {}),
        ("tril", (a,), {}),
        ("triu", (v,), {"k": 1}),
        ("diag", (v,), {}),
        ("diag", (a,), {"k": 1}),
        ("diagflat", (a,), {}),
        ("vander", (v,), {"N": 4}),
        ("meshgrid", (v, nn.arange(2.0)), {}),
        ("indices", ((2, 3),), {}),
        ("indices", ((2, 3),), {"sparse": True}),
        ("tril_indices", (3,), {}),
        ("triu_indices_from", (a,), {}),
        ("diag_indices", (3,), {}),
        ("diag_indices_from", (nn.ones((3, 3)),), {}),
        ("hanning", (5,), {}),
        ("kaiser", (5, 2.0), {}),
    ]:
        assert core(name, *args, **kwargs), (name, args, kwargs)
    # NumPy decides these
    assert not core("full", 3, 300, dtype="int8")
    assert not core("arange", 0.0, 3.0, dtype="int64")
    assert not core("zeros", (2,), dtype="U3")


def test_creation_matches_numpy():
    a = numpy.arange(6.0).reshape(2, 3)
    na = nn.asarray(a)
    pairs = [
        (numers.full((2, 2), 7), numpy.full((2, 2), 7)),
        (numers.ones_like(na.T, dtype="uint8"), numpy.ones_like(a.T, dtype="uint8")),
        (numers.linspace(-1, 1, 5, dtype="int32"), numpy.linspace(-1, 1, 5, dtype="int32")),
        (numers.eye(3, 4, k=-1, dtype="int16"), numpy.eye(3, 4, k=-1, dtype="int16")),
        (numers.tril(na, -1), numpy.tril(a, -1)),
        (numers.vander(nn.asarray(numpy.array([1, 2, 3])), 3), numpy.vander([1, 2, 3], 3)),
        (numers.indices((2, 3), dtype="int8"), numpy.indices((2, 3), dtype="int8")),
    ]
    for got, want in pairs:
        got = got.to_numpy()
        assert got.dtype == want.dtype and got.shape == want.shape
        assert got.flags.f_contiguous == want.flags.f_contiguous
        numpy.testing.assert_array_equal(got, want)
    x, y = numers.meshgrid(nn.arange(3), nn.arange(2))
    want_x, want_y = numpy.meshgrid(numpy.arange(3), numpy.arange(2))
    numpy.testing.assert_array_equal(x.to_numpy(), want_x)
    numpy.testing.assert_array_equal(y.to_numpy(), want_y)
    d = numers.diag(na)
    assert not d.to_numpy().flags.writeable


def test_math_helpers_run_in_core():
    a = nn.asarray(numpy.array([[1.25, numpy.nan], [numpy.inf, -numpy.inf]]))
    i = nn.asarray(numpy.array([15, 25, -35], dtype=numpy.int32))
    for name, args, kwargs in [
        ("round", (a, 1), {}),
        ("round", (i, -1), {}),
        ("isposinf", (a,), {}),
        ("isneginf", (i,), {}),
        ("nan_to_num", (a,), {"nan": -1.0}),
        ("isclose", (a, 1.25), {}),
        ("allclose", (a, a), {"equal_nan": True}),
        ("array_equal", (a, a), {"equal_nan": True}),
        ("array_equiv", (i, 15), {}),
        ("sinc", (i,), {}),
        ("i0", (a[0:1, 0:1],), {}),
        ("unwrap", (nn.asarray(numpy.array([0.0, 6.0])),), {}),
    ]:
        assert core(name, *args, **kwargs), (name, args, kwargs)
    numpy.testing.assert_array_equal(numers.round(i, -1).to_numpy(), [20, 20, -40])
    b = nn.asarray(numpy.array([numpy.nan, 1.0]))
    assert numers.nan_to_num(b, copy=False) is b and b[0] == 0.0


def test_nan_functions_run_in_core():
    a = nn.asarray(numpy.array([[1.0, numpy.nan, 3.0], [4.0, 5.0, numpy.nan]]))
    i = nn.asarray(numpy.array([[3, 1, 2], [9, 8, 7]]))
    for name, args, kwargs in [
        ("nansum", (a,), {"axis": 0}),
        ("nanprod", (a,), {}),
        ("nanmin", (a,), {"axis": 1}),
        ("nanmax", (a,), {"keepdims": True}),
        ("nanmean", (a,), {}),
        ("nanvar", (a,), {"ddof": 1}),
        ("nanstd", (a,), {"axis": 1}),
        ("ptp", (i,), {"axis": 0}),
        ("nanargmin", (a,), {"axis": 1}),
        ("nanargmax", (a,), {}),
        ("average", (a[:, :1],), {"weights": [1.0, 3.0], "axis": 0, "returned": True}),
        ("nancumsum", (a,), {"axis": 1}),
        ("nancumprod", (a,), {}),
        ("cumulative_sum", (i,), {"axis": 1, "include_initial": True}),
        ("cumulative_prod", (nn.arange(4.0),), {}),
        ("nanmedian", (a,), {"axis": 0}),
        ("nanquantile", (a, [0.25, 0.5]), {"axis": 1}),
        ("nanpercentile", (i, 50.0), {}),
    ]:
        assert core(name, *args, **kwargs), (name, args, kwargs)
    # A slice of NaNs only: NumPy warns or raises
    allnan = nn.asarray(numpy.array([numpy.nan, numpy.nan]))
    assert not core("nanmax", allnan)
    assert not core("nanargmin", allnan)
    got = numers.nanquantile(a, [0.25, 0.5], axis=1).to_numpy()
    want = numpy.nanquantile(a.to_numpy(), [0.25, 0.5], axis=1)
    numpy.testing.assert_allclose(got, want)
    avg, sow = numers.average(a[:, :1], weights=[1.0, 3.0], axis=0, returned=True)
    numpy.testing.assert_allclose(avg.to_numpy(), [3.25])
    numpy.testing.assert_allclose(sow.to_numpy(), [4.0])
