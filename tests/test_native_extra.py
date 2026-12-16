"""Tests proving the extra group (differences, integrals, statistics, histograms, sets) runs in the
core in native mode."""

import numpy
import pytest

import numers
import numers.native as nn

pytestmark = pytest.mark.skipif(not numers._NATIVE, reason="the core path runs in native mode")


def core(name, *args, **kwargs):
    """Whether numers' Rust code ran the call; in native mode a migrated function only runs in
    the core or leaves the call to NumPy."""
    return getattr(numers, name)._in_rust(*args, **kwargs)


def test_extra_runs_in_core():
    a = nn.asarray(numpy.array([[1, 0, 4], [3, 1, 2]], dtype="int32"))
    f = nn.arange(6.0)
    x = nn.asarray(numpy.array([1.0, 2.0, 3.0, 4.0]))
    y = nn.asarray(numpy.array([1.0, 2.0, 2.5, 4.0]))
    q = nn.asarray(numpy.array([3, 1, 2], dtype="q"))
    i8 = nn.asarray(numpy.array([3, 1, 2], dtype="int64"))
    for name, args, kwargs in [
        ("diff", (a,), {}),
        ("diff", (a,), {"axis": 0, "prepend": 0, "append": 1.5}),
        ("ediff1d", (a,), {"to_begin": -1}),
        ("gradient", (f,), {}),
        ("gradient", (a, 2.0, [0.0, 1.0, 3.0]), {}),
        ("trapezoid", (a,), {"axis": 0}),
        ("trapezoid", (f,), {"dx": 0.5}),
        ("convolve", (f, x), {}),
        ("correlate", (f, 2.0), {"mode": "same"}),
        ("interp", (2.5, x, y), {}),
        ("interp", (f, [0.0, 10.0], [1.0, 2.0]), {"period": 7.0}),
        ("cov", (a,), {"fweights": [1, 2, 1]}),
        ("corrcoef", (x, y), {}),
        ("digitize", (f, x), {"right": True}),
        ("histogram_bin_edges", (f,), {"bins": "auto"}),
        ("histogram_bin_edges", (f,), {"bins": [0.0, 1.0, 5.0]}),
        ("histogram2d", (x, y), {"bins": [2, 3]}),
        ("histogramdd", (nn.stack([x, y], axis=1),), {"bins": 2}),
        ("lexsort", ((x, y),), {}),
        ("isin", (a, q), {"invert": True}),
        ("intersect1d", (a, i8), {"return_indices": True}),
        ("union1d", (a, i8), {}),
        ("setdiff1d", (i8, a), {}),
        ("setxor1d", (q, q), {}),
        ("unique_all", (a,), {}),
        ("unique_counts", (q,), {}),
        ("unique_inverse", (numpy.array(5),), {}),
        ("unique_values", (x,), {}),
    ]:
        assert core(name, *args, **kwargs), (name, args, kwargs)
    # NumPy decides these
    nan = nn.asarray(numpy.array([numpy.nan, 1.0]))
    assert not core("diff", [1, 2, 4])
    assert not core("ediff1d", a, to_begin=1.5)
    assert not core("gradient", nn.asarray(numpy.array([1.0, 2.0])), edge_order=2)
    assert not core("convolve", nn.asarray(numpy.array([], dtype=float)), x)
    assert not core("cov", nn.asarray(numpy.array([5.0])))
    assert not core("corrcoef", x, bias=True)
    assert not core("histogram2d", x, y, bins=x)
    assert not core("isin", f, x, kind="table")
    assert not core("intersect1d", nan, x)
    assert not core("unique_counts", nan)
    assert not core("union1d", a, q)  # long long next to another type


def test_extra_values_match_numpy():
    a = numpy.array([[1, 0, 4], [3, 1, 2]], dtype="int32")
    q = numpy.array([3, 1, 2, 3], dtype="q")
    f = numpy.array([1.0, 2.0, 4.0, 7.0], dtype="float32")
    for name, args, kwargs in [
        ("diff", (a,), {"axis": 0, "prepend": 0, "append": 1.5}),
        ("diff", (q,), {"n": 2}),
        ("ediff1d", (q,), {"to_end": [7, 8]}),
        ("gradient", (f, [0.0, 1.0, 1.5, 3.0]), {}),
        ("trapezoid", (f,), {"dx": 0.5}),
        ("convolve", (q, q), {"mode": "same"}),
        ("cov", (a,), {}),
        ("corrcoef", (f, f[::-1]), {}),
        ("histogram_bin_edges", (f,), {"bins": "fd"}),
        ("setdiff1d", (a, q), {}),
        ("union1d", (q, q), {}),
    ]:
        want = getattr(numpy, name)(*args, **kwargs)
        got = getattr(numers, name)(*[nn.asarray(x) if isinstance(x, numpy.ndarray) else x for x in args], **kwargs)
        for g, w in zip(got, want) if isinstance(want, tuple) else [(got, want)]:
            assert numpy.asarray(g).dtype == w.dtype, name
            numpy.testing.assert_allclose(numpy.asarray(g), w, rtol=1e-6)
    u = numers.unique_inverse(nn.asarray(q))
    assert u.inverse_indices.dtype == numpy.intp and u.values.dtype.char == "q"
    h, edges = numers.histogramdd(nn.asarray(numpy.column_stack([f, f])), bins=2)
    assert type(edges) is list and edges[0].dtype == numpy.float32 and float(h.sum()) == 4.0
