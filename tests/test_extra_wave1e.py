"""Targeted tests for Wave 1e functions."""

import warnings

import numpy
import pytest

import numers

NATIVE = not issubclass(numers.Array, numpy.ndarray)  # numers' own array holds 0-d arrays too


def ours(a):
    if isinstance(a, (list, tuple)):
        return type(a)(ours(x) for x in a)
    return numers.asarray(a) if type(a) is numpy.ndarray and a.ndim else a


def outcome(f, args, kwargs=None):
    kwargs = kwargs or {}
    with warnings.catch_warnings(record=True) as log:
        warnings.simplefilter("always")
        try:
            res = f(*args, **kwargs)
        except Exception as exc:
            res = (type(exc), str(exc))
    return res, [(w.category, str(w.message)) for w in log]


def check_one(got, want, ulp=0, check_flags=False):
    if isinstance(want, (tuple, list)):
        assert type(got) is type(want) and len(got) == len(want)
        if isinstance(want, tuple) and len(want) == 2 and isinstance(want[0], type) and issubclass(want[0], Exception):
            assert got[0] is want[0]
            return
        for g, w in zip(got, want, strict=True):
            check_one(g, w, ulp=ulp, check_flags=check_flags)
        return
    if not isinstance(want, numpy.ndarray):
        assert type(got) is type(want), f"{type(got)} != {type(want)}"
        if ulp > 0 and isinstance(want, numpy.floating):
            g, w = float(got), float(want)
            if numpy.isnan(w):
                assert numpy.isnan(g)
            else:
                assert abs(g - w) <= ulp * numpy.spacing(abs(w)) or g == w
        else:
            numpy.testing.assert_equal(got, want)
        return
    assert type(got) is (numers.Array if want.ndim or NATIVE else numpy.ndarray), f"{type(got)} for ndim={want.ndim}"
    assert (got.dtype, got.dtype.char, got.shape) == (want.dtype, want.dtype.char, want.shape)
    if check_flags:
        assert str(got.flags) == str(want.flags)
    g, w = numpy.asarray(got), want
    if ulp == 0 or w.dtype.kind != "f":
        numpy.testing.assert_array_equal(g, w, strict=True)
    else:
        with numpy.errstate(all="ignore"):
            good = (
                (g == w)
                | (numpy.isnan(g) & numpy.isnan(w))
                | (abs(g - w) <= ulp * numpy.spacing(abs(w)))
            )
        assert good.all(), f"{g[~good]} != {w[~good]}"


def check_call(name, args, kwargs=None, ulp=0, check_flags=False, expect_rust=None):
    kwargs = kwargs or {}
    np_fn = getattr(numpy, name)
    nr_fn = getattr(numers, name)
    if expect_rust is not None:
        assert nr_fn._in_rust(*[ours(a) for a in args], **kwargs) is expect_rust, (name, args, kwargs)
    want, want_log = outcome(np_fn, args, kwargs)
    got, got_log = outcome(nr_fn, [ours(a) for a in args], kwargs)
    assert got_log == want_log, f"{name}: {got_log} != {want_log}"
    check_one(got, want, ulp=ulp, check_flags=check_flags)


def test_diff():
    for dt in ("?", "b", "B", "i", "q", "f", "d"):
        a = numpy.array([[1, 0, 1, 2], [3, 1, 4, 1]], dtype=dt)
        check_call("diff", [a], {"n": 1, "axis": 1}, check_flags=True, expect_rust=True)
        check_call("diff", [a], {"n": 2, "axis": -1}, check_flags=True, expect_rust=True)
        check_call("diff", [a], {"n": 1, "axis": 0}, check_flags=True, expect_rust=True)
        check_call("diff", [a], {"n": 0}, expect_rust=True)
        check_call("diff", [a], {"n": 5, "axis": 1}, expect_rust=True)
        check_call("diff", [numpy.asfortranarray(a)], {"n": 1, "axis": 1}, check_flags=True, expect_rust=True)

    a = numpy.array([1, 2, 4, 7], dtype=numpy.int32)
    check_call("diff", [a], {"prepend": 0, "append": 10}, expect_rust=True)
    check_call("diff", [a], {"prepend": numpy.array([0], dtype=numpy.int32)}, expect_rust=True)
    check_call("diff", [a], {"prepend": 0.5}, expect_rust=True)
    # Fallbacks
    check_call("diff", [a], {"n": -1}, expect_rust=False)
    check_call("diff", [a], {"axis": None}, expect_rust=False)


def test_ediff1d():
    for dt in ("b", "B", "i", "q", "f", "d"):
        a = numpy.array([[1, 2, 4], [7, 0, 5]], dtype=dt)
        check_call("ediff1d", [a], expect_rust=True)
        check_call("ediff1d", [a.T], expect_rust=True)
    a = numpy.array([1, 2, 4], dtype=numpy.int16)
    check_call("ediff1d", [a], {"to_begin": -9, "to_end": numpy.array([88, 99], dtype=numpy.int16)}, expect_rust=True)
    check_call("ediff1d", [a], {"to_end": 99999}, expect_rust=True)
    # Fallbacks: bool or incompatible casting
    check_call("ediff1d", [numpy.array([True, False])], expect_rust=False)
    check_call("ediff1d", [a], {"to_begin": 1.5}, expect_rust=False)


def test_gradient():
    for dt in ("i", "q", "f", "d"):
        f1 = numpy.array([1, 2, 4, 7, 11, 16], dtype=dt)
        check_call("gradient", [f1], ulp=8, expect_rust=True)
        check_call("gradient", [f1, 2.0], {"edge_order": 2}, ulp=8, expect_rust=True)
        coords = numpy.array([0.0, 1.0, 1.5, 3.5, 4.0, 6.0])
        check_call("gradient", [f1, coords], {"edge_order": 1}, ulp=8, expect_rust=True)
        check_call("gradient", [f1, coords], {"edge_order": 2}, ulp=8, expect_rust=True)

        f2 = numpy.array([[1, 2, 6], [3, 4, 5], [7, 8, 9]], dtype=dt)
        check_call("gradient", [f2], ulp=8, expect_rust=True)
        check_call("gradient", [f2, 2.0, numpy.array([1.0, 1.5, 3.5])], ulp=8, expect_rust=True)
        check_call("gradient", [f2], {"axis": 0}, ulp=8, expect_rust=True)
        check_call("gradient", [f2], {"axis": (1,)}, ulp=8, expect_rust=True)

    # Fallbacks
    check_call("gradient", [numpy.array([True, False, True])], expect_rust=False)
    check_call("gradient", [numpy.array([1.0, 2.0])], {"edge_order": 2}, expect_rust=False)
    check_call("gradient", [numpy.array([1.0, 2.0])], {"edge_order": 3}, expect_rust=False)


def test_trapezoid():
    for dt in ("i", "q", "f", "d"):
        y = numpy.array([1, 2, 4], dtype=dt)
        check_call("trapezoid", [y], ulp=4, expect_rust=True)
        check_call("trapezoid", [y], {"dx": 2.0}, ulp=4, expect_rust=True)
        x = numpy.array([0.0, 1.5, 4.0], dtype=dt if dt in ("f", "d") else "d")
        check_call("trapezoid", [y, x], ulp=4, expect_rust=True)
    check_call("trapezoid", [numpy.array([1, 2, 4], dtype="?")], expect_rust=False)

    y2 = numpy.arange(6.0).reshape(2, 3)
    check_call("trapezoid", [y2], {"axis": 0}, ulp=4, expect_rust=True)
    check_call("trapezoid", [y2], {"axis": 1, "x": numpy.array([0.0, 2.0, 5.0])}, ulp=4, expect_rust=True)
    check_call("trapezoid", [numpy.array([], dtype=numpy.float64)], expect_rust=True)
    check_call("trapezoid", [numpy.array([5.0])], expect_rust=True)


def test_convolve_and_correlate():
    for dt in ("?", "b", "i", "q", "f", "d"):
        a = numpy.array([1, 2, 3, 4], dtype=dt)
        v = numpy.array([0, 1, 2], dtype=dt)
        for mode in ("full", "same", "valid"):
            check_call("convolve", [a, v], {"mode": mode}, ulp=4, expect_rust=True)
            check_call("convolve", [v, a], {"mode": mode}, ulp=4, expect_rust=True)
            check_call("correlate", [a, v], {"mode": mode}, ulp=4, expect_rust=True)
            check_call("correlate", [v, a], {"mode": mode}, ulp=4, expect_rust=True)
    # Fallbacks
    check_call("convolve", [numpy.array([]), numpy.array([1.0])], expect_rust=False)
    check_call("correlate", [numpy.array([1.0]), numpy.array([2.0])], {"mode": "bad"}, expect_rust=False)


def test_interp():
    xp = numpy.array([1.0, 2.0, 3.0])
    fp = numpy.array([3.0, 2.0, 0.0])
    for x in (
        numpy.array([0.0, 1.0, 1.5, 2.72, 3.14, float("nan")]),
        numpy.array([[0.5, 2.5], [3.5, 1.0]], dtype=numpy.float32),
        numpy.array([1, 2, 3], dtype=numpy.int32),
        numpy.array(1.5),
        1.5,
    ):
        check_call("interp", [x, xp, fp], ulp=4, expect_rust=True)
        check_call("interp", [x, xp, fp], {"left": -1.0, "right": 99.0}, ulp=4, expect_rust=True)

    px = numpy.array([-180.0, -170.0, -185.0, 185.0, -10.0, 365.0])
    pxp = numpy.array([190.0, -190.0, 350.0, -350.0])
    pfp = numpy.array([5.0, 10.0, 3.0, 4.0])
    check_call("interp", [px, pxp, pfp], {"period": 360.0}, ulp=4, expect_rust=True)
    # Fallbacks
    check_call("interp", [px, pxp, pfp], {"period": 0.0}, expect_rust=False)
    check_call("interp", [px, numpy.array([]), numpy.array([])], expect_rust=False)


def test_cov_and_corrcoef():
    for dt in ("i", "f", "d"):
        m = numpy.array([[0, 1, 2], [2, 1, 0]], dtype=dt)
        check_call("cov", [m], ulp=8, expect_rust=True)
        check_call("cov", [m], {"bias": True}, ulp=8, expect_rust=True)
        check_call("cov", [m], {"ddof": 0}, ulp=8, expect_rust=True)
        check_call("cov", [m.T], {"rowvar": False}, ulp=8, expect_rust=True)
        check_call("cov", [m], {"dtype": numpy.float32}, ulp=8, expect_rust=True)
        check_call("corrcoef", [m], ulp=8, expect_rust=True)
        check_call("corrcoef", [m], {"dtype": numpy.float32}, ulp=8, expect_rust=True)

    x1 = numpy.array([1.0, 2.0, 3.0])
    y1 = numpy.array([4.0, 5.0, 7.0])
    check_call("cov", [x1], ulp=8, expect_rust=True)
    check_call("cov", [x1, y1], ulp=8, expect_rust=True)
    check_call("cov", [x1], {"fweights": numpy.array([1, 2, 1]), "aweights": numpy.array([1.0, 2.0, 1.0])}, ulp=8, expect_rust=True)
    check_call("cov", [numpy.empty((0, 3))], expect_rust=True)
    check_call("corrcoef", [x1], ulp=8, expect_rust=True)
    check_call("corrcoef", [x1, y1], ulp=8, expect_rust=True)

    # Fallbacks (warnings / deprecations / errors)
    check_call("cov", [numpy.array([5.0])], expect_rust=False)
    check_call("corrcoef", [x1], {"bias": True}, expect_rust=False)
    check_call("corrcoef", [numpy.array([[1.0, 1.0], [1.0, 2.0]])], expect_rust=False)


def test_digitize():
    bins_inc = numpy.array([0.0, 1.0, 2.0, 3.0])
    bins_dec = numpy.array([3.0, 2.0, 1.0, 0.0])
    x = numpy.array([-1.0, 0.0, 1.0, 2.0, 3.0, 4.0, float("nan")])
    for b in (bins_inc, bins_dec):
        for right in (False, True):
            check_call("digitize", [x, b], {"right": right}, expect_rust=True)
            check_call("digitize", [x.reshape(1, 7), b], {"right": right}, expect_rust=True)
    check_call("digitize", [1.5, bins_inc], expect_rust=True)
    check_call("digitize", [numpy.array(1.5), bins_inc], expect_rust=True)
    # Non-monotonic fallback
    check_call("digitize", [x, numpy.array([1.0, 3.0, 2.0])], expect_rust=False)


def test_histograms():
    a = numpy.array([1.0, 2.0, 3.0, 4.0, 2.5, 3.5])
    for bins in (4, "auto", "fd", "doane", "scott", "stone", "rice", "sturges", "sqrt", numpy.array([1.0, 2.5, 4.0])):
        check_call("histogram_bin_edges", [a], {"bins": bins}, ulp=8, expect_rust=True)
    check_call("histogram_bin_edges", [a.astype(numpy.float32)], {"bins": 3}, ulp=8, expect_rust=True)
    check_call("histogram_bin_edges", [numpy.array([], dtype=numpy.float64)], {"bins": 3}, ulp=8, expect_rust=True)

    x = numpy.array([1.0, 2.0, 3.0, 4.0])
    y = numpy.array([1.0, 2.0, 2.5, 4.0])
    check_call("histogram2d", [x, y], {"bins": 2}, ulp=8, expect_rust=True)
    check_call("histogram2d", [x, y], {"bins": [2, 3], "range": [[0.0, 5.0], [0.0, 5.0]]}, ulp=8, expect_rust=True)
    check_call("histogram2d", [x.astype(numpy.float32), y.astype(numpy.float32)], {"bins": 2, "density": True}, ulp=8, expect_rust=True)
    check_call("histogram2d", [x, y], {"bins": 2, "weights": numpy.array([1.0, 2.0, 1.0, 3.0])}, ulp=8, expect_rust=True)

    s2d = numpy.column_stack([x, y])
    check_call("histogramdd", [s2d], {"bins": 2}, ulp=8, expect_rust=True)
    check_call("histogramdd", [[x, y]], {"bins": [2, 3], "density": True}, ulp=8, expect_rust=True)


def test_lexsort():
    a = numpy.array([1, 2, 1, 2])
    b = numpy.array([3, 1, 2, 1])
    check_call("lexsort", [(b, a)], expect_rust=True)
    check_call("lexsort", [[b.astype(numpy.float32), a.astype(numpy.int64)]], expect_rust=True)
    mat = numpy.array([[3, 1, 2], [1, 2, 1]])
    check_call("lexsort", [mat], {"axis": 0}, expect_rust=True)
    mat3 = numpy.array([[[3, 1], [2, 4]], [[1, 1], [1, 0]]])
    check_call("lexsort", [mat3], {"axis": 0}, expect_rust=True)
    check_call("lexsort", [mat3], {"axis": 1}, expect_rust=True)
    # Fallbacks
    check_call("lexsort", [mat], {"axis": 1}, expect_rust=False)
    check_call("lexsort", [()], expect_rust=False)


def test_set_operations():
    for dt in ("?", "b", "i", "q", "f", "d"):
        a1 = numpy.array([[1, 2, 3], [2, 4, 1]], dtype=dt)
        a2 = numpy.array([2, 3, 5], dtype=dt)
        for inv in (False, True):
            for au in (False, True):
                check_call("isin", [a1, a2], {"assume_unique": au, "invert": inv}, expect_rust=True)
        check_call("intersect1d", [a1, a2], expect_rust=True)
        check_call("intersect1d", [a1, a2], {"return_indices": True}, expect_rust=True)
        check_call("union1d", [a1, a2], expect_rust=True)
        check_call("setdiff1d", [a1, a2], expect_rust=True)
        check_call("setxor1d", [a1, a2], expect_rust=True)

    # Mixed dtypes & assume_unique
    m1 = numpy.array([3, 1, 2, 2], dtype=numpy.int32)
    m2 = numpy.array([2, 4], dtype=numpy.int64)
    check_call("setdiff1d", [m1, m2], expect_rust=True)
    check_call("setdiff1d", [numpy.array([3, 1, 2], dtype=numpy.int32), m2], {"assume_unique": True}, expect_rust=True)
    check_call("intersect1d", [numpy.array([3, 1, 2]), numpy.array([2, 3, 4])], {"assume_unique": True, "return_indices": True}, expect_rust=True)
    check_call("setxor1d", [numpy.array([3, 1, 2]), numpy.array([2, 3, 4])], {"assume_unique": True}, expect_rust=True)

    # NaN behavior and 0D
    nan_arr = numpy.array([float("nan"), 1.0, 2.0])
    check_call("isin", [nan_arr, numpy.array([float("nan"), 2.0])], expect_rust=True)
    check_call("isin", [2, m2], expect_rust=True)
    check_call("union1d", [nan_arr, numpy.array([float("nan"), 3.0])], expect_rust=True)
    check_call("intersect1d", [nan_arr, numpy.array([float("nan"), 2.0])], expect_rust=False)
    check_call("isin", [nan_arr, numpy.array([2.0])], {"kind": "table"}, expect_rust=False)


def test_unique_variants():
    for dt in ("?", "b", "i", "q", "f", "d"):
        a = numpy.array([[2, 1], [1, 3]], dtype=dt)
        check_call("unique_all", [a], expect_rust=True)
        check_call("unique_counts", [a], expect_rust=True)
        check_call("unique_inverse", [a], expect_rust=True)

        # unique_values does not guarantee sorted order in NumPy 2.3+
        assert numers.unique_values._in_rust(ours(a))
        got = numers.unique_values(ours(a))
        want = numpy.unique_values(a)
        assert type(got) is numers.Array and got.dtype == want.dtype
        numpy.testing.assert_array_equal(numpy.sort(numpy.asarray(got)), numpy.sort(want), strict=True)

    # 0D array
    z = numpy.array(5)
    check_call("unique_all", [z], expect_rust=True)
    check_call("unique_inverse", [z], expect_rust=True)

    # NaN fallback (equal_nan=False)
    nan_a = numpy.array([1.0, float("nan"), float("nan")])
    for name in ("unique_all", "unique_counts", "unique_inverse"):
        check_call(name, [nan_a], expect_rust=False)
    assert not numers.unique_values._in_rust(ours(nan_a))
