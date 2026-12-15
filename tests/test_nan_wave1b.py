"""Targeted tests for Wave 1b NaN reductions, quantiles, ptp, average, and cumulative ops."""

import warnings

import numpy
import pytest

import numers


def ours(a):
    return a.view(numers.Array) if type(a) is numpy.ndarray and a.ndim else a


def outcome(f, args, kwargs=None):
    kwargs = kwargs or {}
    with warnings.catch_warnings(record=True) as log:
        warnings.simplefilter("always")
        try:
            res = f(*args, **kwargs)
        except Exception as exc:
            res = (type(exc), str(exc))
    return res, [(w.category, str(w.message)) for w in log]


def check_one(got, want, ulp=0, check_flags=True):
    if isinstance(want, tuple):
        assert isinstance(got, tuple) and len(got) == len(want)
        if len(want) == 2 and isinstance(want[0], type) and issubclass(want[0], Exception):
            assert got == want
            return
        for g, w in zip(got, want, strict=True):
            check_one(g, w, ulp=ulp, check_flags=check_flags)
        return
    if not isinstance(want, numpy.ndarray):
        assert type(got) is type(want), f"{type(got)} != {type(want)}"
        numpy.testing.assert_equal(got, want)
        return
    assert type(got) is (numers.Array if want.ndim else numpy.ndarray)
    assert (got.dtype, got.dtype.char, got.shape) == (want.dtype, want.dtype.char, want.shape)
    if check_flags:
        assert str(got.flags) == str(want.flags)
        assert [s for s, n in zip(got.strides, got.shape) if n > 1] == [
            s for s, n in zip(want.strides, want.shape) if n > 1
        ]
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


def check_call(name, args, kwargs=None, ulp=0, check_flags=True, check_warnings=True):
    kwargs = kwargs or {}
    np_fn = getattr(numpy, name)
    nr_fn = getattr(numers, name)
    want, want_log = outcome(np_fn, args, kwargs)
    got, got_log = outcome(nr_fn, [ours(a) for a in args], kwargs)
    if check_warnings:
        assert got_log == want_log, f"{name}: {got_log} != {want_log}"
    else:
        assert len(got_log) == len(want_log)
        assert all(g[0] is w[0] for g, w in zip(got_log, want_log, strict=True))
    check_one(got, want, ulp=ulp, check_flags=check_flags)


def test_nansum_nanprod_nanmean_nanvar_nanstd():
    nan = float("nan")
    for dt in ("f", "d"):
        a = numpy.array([[1.0, nan, 3.0], [nan, 5.0, 7.0]], dtype=dt)
        for name in ("nansum", "nanprod", "nanmean", "nanvar", "nanstd"):
            fn = getattr(numers, name)
            for axis in (None, 0, 1, -1, (0, 1)):
                for kd in (False, True):
                    assert fn._in_rust(ours(a), axis=axis, keepdims=kd)
                    check_call(name, [a], {"axis": axis, "keepdims": kd}, ulp=4)
            # Non-contiguous views and Fortran order
            for v in (a.T, a[:, ::-1], numpy.asfortranarray(a)):
                assert fn._in_rust(ours(v), axis=0)
                check_call(name, [v], {"axis": 0}, ulp=4)
                check_call(name, [v], {"axis": None}, ulp=4)

        # ddof on nanvar/nanstd
        for ddof in (0, 1):
            assert numers.nanvar._in_rust(ours(a), axis=1, ddof=ddof)
            assert numers.nanstd._in_rust(ours(a), axis=1, ddof=ddof)
            check_call("nanvar", [a], {"axis": 1, "ddof": ddof}, ulp=4)
            check_call("nanstd", [a], {"axis": 1, "ddof": ddof}, ulp=4)

        # All-NaN slices: nansum/nanprod stay in Rust, nanmean/nanvar/nanstd fall back for exact warning
        all_nan = numpy.array([[nan, nan], [1.0, 3.0]], dtype=dt)
        assert numers.nansum._in_rust(ours(all_nan), axis=1)
        assert numers.nanprod._in_rust(ours(all_nan), axis=1)
        assert not numers.nanmean._in_rust(ours(all_nan), axis=1)
        assert not numers.nanvar._in_rust(ours(all_nan), axis=1)
        assert not numers.nanstd._in_rust(ours(all_nan), axis=1)
        for name in ("nansum", "nanprod", "nanmean", "nanvar", "nanstd"):
            check_call(name, [all_nan], {"axis": 1}, ulp=4)

        # valid_count <= ddof falls back for exact warning
        one_valid = numpy.array([3.0, nan], dtype=dt)
        assert not numers.nanvar._in_rust(ours(one_valid), ddof=1)
        assert not numers.nanstd._in_rust(ours(one_valid), ddof=2)
        check_call("nanvar", [one_valid], {"ddof": 1})
        check_call("nanstd", [one_valid], {"ddof": 2})

        # Empty array and -0.0 signbit
        empty = numpy.zeros((0, 3), dtype=dt)
        check_call("nansum", [empty], {"axis": 0})
        check_call("nanprod", [empty], {"axis": None})
        neg_zero = numpy.array([-0.0, nan], dtype=dt)
        check_call("nansum", [neg_zero])
        assert numpy.signbit(numers.nansum(ours(neg_zero))) == numpy.signbit(numpy.nansum(neg_zero))

    # Non-float dtypes delegate to non-NaN paths in Rust
    for dt in ("?", "b", "B", "i", "Q"):
        ia = numpy.array([[1, 0, 2], [3, 4, 5]], dtype=dt)
        for name in ("nansum", "nanprod", "nanmean", "nanvar", "nanstd"):
            assert getattr(numers, name)._in_rust(ours(ia), axis=1)
            check_call(name, [ia], {"axis": 1}, ulp=4)


def test_nanmin_nanmax_nanargmin_nanargmax():
    nan = float("nan")
    for dt in ("f", "d"):
        a = numpy.array([[nan, 4.0, 1.0], [4.0, nan, 2.0]], dtype=dt)
        for name in ("nanmin", "nanmax", "nanargmin", "nanargmax"):
            fn = getattr(numers, name)
            for axis in (None, 0, 1, -1):
                for kd in (False, True):
                    assert fn._in_rust(ours(a), axis=axis, keepdims=kd)
                    check_call(name, [a], {"axis": axis, "keepdims": kd})

        # Ties select first non-NaN index
        ties = numpy.array([nan, 2.0, nan, 2.0, 1.0, 1.0], dtype=dt)
        assert numers.nanargmax._in_rust(ours(ties))
        assert numers.nanargmin._in_rust(ours(ties))
        check_call("nanargmax", [ties])
        check_call("nanargmin", [ties])

        # Long array (> 1024) spanning multiple SIMD pieces
        big = numpy.full(1500, nan, dtype=dt)
        big[1200] = -7.0
        big[1350] = 42.0
        assert numers.nanmin._in_rust(ours(big))
        assert numers.nanargmax._in_rust(ours(big))
        check_call("nanmin", [big])
        check_call("nanmax", [big])
        check_call("nanargmin", [big])
        check_call("nanargmax", [big])

        # All-NaN slices fall back cleanly for exact warning/exception
        all_nan = numpy.array([[nan, nan], [1.0, 2.0]], dtype=dt)
        for name in ("nanmin", "nanmax", "nanargmin", "nanargmax"):
            assert not getattr(numers, name)._in_rust(ours(all_nan), axis=1)
            check_call(name, [all_nan], {"axis": 1}, check_warnings=False)
        check_call("nanmin", [numpy.array([nan], dtype=dt)], check_warnings=False)
        check_call("nanargmin", [numpy.array([nan], dtype=dt)])

    # Non-float dtypes
    ia = numpy.array([[3, 1, 4], [1, 5, 9]], dtype="i")
    for name in ("nanmin", "nanmax", "nanargmin", "nanargmax"):
        assert getattr(numers, name)._in_rust(ours(ia))
        assert getattr(numers, name)._in_rust(ours(ia), axis=1, keepdims=True)
        check_call(name, [ia])
        check_call(name, [ia], {"axis": 1, "keepdims": True})


def test_nancumsum_nancumprod_and_array_api_cumulative():
    nan = float("nan")
    for dt in ("f", "d"):
        a = numpy.array([[1.0, nan, 2.0], [nan, 3.0, 4.0]], dtype=dt)
        for name in ("nancumsum", "nancumprod"):
            fn = getattr(numers, name)
            for axis in (None, 0, 1, -1):
                assert fn._in_rust(ours(a), axis=axis)
                check_call(name, [a], {"axis": axis})
            check_call(name, [numpy.asfortranarray(a)], {"axis": 1})

        # Signbit on nancumsum(-0.0, nan)
        nz = numpy.array([-0.0, nan], dtype=dt)
        got = numers.nancumsum(ours(nz))
        want = numpy.nancumsum(nz)
        numpy.testing.assert_array_equal(numpy.signbit(numpy.asarray(got)), numpy.signbit(want))

        # cumulative_sum / cumulative_prod
        v = numpy.array([-0.0, 2.0, 3.0], dtype=dt)
        for name in ("cumulative_sum", "cumulative_prod"):
            fn = getattr(numers, name)
            for inc in (False, True):
                assert fn._in_rust(ours(v), include_initial=inc)
                check_call(name, [v], {"include_initial": inc})
                if inc:
                    g = numpy.asarray(fn(ours(v), include_initial=True))
                    w = getattr(numpy, name)(v, include_initial=True)
                    numpy.testing.assert_array_equal(numpy.signbit(g), numpy.signbit(w))

            for axis in (0, 1, -1):
                for inc in (False, True):
                    assert fn._in_rust(ours(a), axis=axis, include_initial=inc)
                    check_call(name, [a], {"axis": axis, "include_initial": inc})

            # ndim > 1 with axis=None falls back to NumPy for exact ValueError
            assert not fn._in_rust(ours(a))
            check_call(name, [a])
            # Positional-only x fallback
            check_call(name, [], {"x": a})

    # Ints & bools
    for dt in ("?", "b", "B", "i", "Q"):
        v = numpy.array([1, 2, 0, 3], dtype=dt)
        for name in ("nancumsum", "nancumprod"):
            assert getattr(numers, name)._in_rust(ours(v))
            check_call(name, [v])
        for name in ("cumulative_sum", "cumulative_prod"):
            for inc in (False, True):
                assert getattr(numers, name)._in_rust(ours(v), include_initial=inc)
                check_call(name, [v], {"include_initial": inc})

    # Empty 1D with include_initial=True
    empty = numpy.array([], dtype="d")
    assert numers.cumulative_sum._in_rust(ours(empty), include_initial=True)
    check_call("cumulative_sum", [empty], {"include_initial": True})
    check_call("cumulative_prod", [empty], {"include_initial": True})


def test_nanmedian_nanpercentile_nanquantile():
    nan = float("nan")
    for dt in ("f", "d"):
        a = numpy.array([[7.0, nan, 1.0, 3.0], [2.0, 5.0, nan, 6.0]], dtype=dt)
        for axis in (None, 0, 1):
            for kd in (False, True):
                assert numers.nanmedian._in_rust(ours(a), axis=axis, keepdims=kd)
                check_call("nanmedian", [a], {"axis": axis, "keepdims": kd}, ulp=4, check_flags=False)
                for q in (0.0, 0.25, 0.5, 1.0, [0.25, 0.75]):
                    assert numers.nanquantile._in_rust(ours(a), q, axis=axis, keepdims=kd)
                    check_call("nanquantile", [a, q], {"axis": axis, "keepdims": kd}, ulp=4, check_flags=False)
                for p in (0, 25.0, 50, [25, 75]):
                    assert numers.nanpercentile._in_rust(ours(a), p, axis=axis, keepdims=kd)
                    check_call("nanpercentile", [a, p], {"axis": axis, "keepdims": kd}, ulp=4, check_flags=False)

        # All-NaN slice falls back cleanly for exact RuntimeWarning
        all_nan = numpy.array([[nan, nan], [1.0, 3.0]], dtype=dt)
        assert not numers.nanmedian._in_rust(ours(all_nan), axis=1)
        assert not numers.nanpercentile._in_rust(ours(all_nan), 50, axis=1)
        assert not numers.nanquantile._in_rust(ours(all_nan), 0.5, axis=1)
        check_call("nanmedian", [all_nan], {"axis": 1}, check_flags=False)
        check_call("nanpercentile", [all_nan, 50], {"axis": 1}, check_flags=False)
        check_call("nanquantile", [all_nan, 0.5], {"axis": 1}, check_flags=False)

        # Unsupported kwargs fall back cleanly
        assert not numers.nanquantile._in_rust(ours(a), 0.5, method="lower")
        assert not numers.nanquantile._in_rust(ours(a), 0.5, weights=numpy.ones_like(a))
        check_call("nanquantile", [a, 0.5], {"method": "lower"})
        check_call("nanquantile", [a, 0.5], {"weights": numpy.ones_like(a)})

    # Integer dtypes
    ia = numpy.array([[7, 1, 3], [2, 4, 6]], dtype="i")
    assert numers.nanmedian._in_rust(ours(ia), axis=1, keepdims=True)
    check_call("nanmedian", [ia], {"axis": 1, "keepdims": True}, check_flags=False)
    assert numers.nanpercentile._in_rust(ours(ia), [25, 75], axis=1, keepdims=True)
    check_call("nanpercentile", [ia, [25, 75]], {"axis": 1, "keepdims": True}, check_flags=False)
    check_call("nanquantile", [ia, 0], {"axis": 1}, check_flags=False)


def test_ptp_and_average():
    # ptp on signed, unsigned (wrapping), floats with NaN, bool (fallback)
    for dt in ("b", "B", "h", "H", "i", "I", "q", "Q", "f", "d"):
        a = numpy.array([[10, 2, 25], [3, 50, 7]], dtype=dt)
        for axis in (None, 0, 1, ()):
            for kd in (False, True):
                assert numers.ptp._in_rust(ours(a), axis=axis, keepdims=kd)
                check_call("ptp", [a], {"axis": axis, "keepdims": kd})

    u8 = numpy.array([10, 2, 250], dtype=numpy.uint8)
    assert numers.ptp._in_rust(ours(u8))
    check_call("ptp", [u8])
    i8 = numpy.array([-100, 100], dtype=numpy.int8)
    assert numers.ptp._in_rust(ours(i8))
    check_call("ptp", [i8])
    fnan = numpy.array([1.0, numpy.nan, 5.0], dtype="d")
    assert numers.ptp._in_rust(ours(fnan))
    check_call("ptp", [fnan])
    ba = numpy.array([True, False], dtype=bool)
    assert not numers.ptp._in_rust(ours(ba))
    check_call("ptp", [ba])
    check_call("ptp", [numpy.array([], dtype="d")])

    # average
    for dt in ("?", "b", "i", "f", "d"):
        a = numpy.array([[1, 2, 3], [4, 5, 6]], dtype=dt)
        for axis in (None, 0, 1):
            for ret in (False, True):
                for kd in (False, True):
                    assert numers.average._in_rust(ours(a), axis=axis, returned=ret, keepdims=kd)
                    check_call("average", [a], {"axis": axis, "returned": ret, "keepdims": kd}, ulp=4)

    a = numpy.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype="f")
    w1 = numpy.array([1.0, 2.0, 3.0], dtype="f")
    w2 = numpy.array([[1, 2, 3], [3, 2, 1]], dtype="i")
    for ret in (False, True):
        for kd in (False, True):
            assert numers.average._in_rust(ours(a), axis=1, weights=ours(w1), returned=ret, keepdims=kd)
            check_call("average", [a], {"axis": 1, "weights": w1, "returned": ret, "keepdims": kd}, ulp=4)
            assert numers.average._in_rust(ours(a), axis=1, weights=ours(w2), returned=ret, keepdims=kd)
            check_call("average", [a], {"axis": 1, "weights": w2, "returned": ret, "keepdims": kd}, ulp=4)
            assert numers.average._in_rust(ours(a), weights=ours(w2), returned=ret, keepdims=kd)
            check_call("average", [a], {"weights": w2, "returned": ret, "keepdims": kd}, ulp=4)

    # List weights & zero weights fallback
    assert numers.average._in_rust(ours(a), axis=1, weights=[1, 2, 3], returned=True)
    check_call("average", [a], {"axis": 1, "weights": [1, 2, 3], "returned": True}, ulp=4)
    zero_w = numpy.array([1.0, -1.0, 0.0], dtype="f")
    assert not numers.average._in_rust(ours(a), axis=1, weights=zero_w)
    check_call("average", [a], {"axis": 1, "weights": zero_w})

    # Fortran order average with returned=True
    af = numpy.asfortranarray(numpy.arange(24.0, dtype="d").reshape(2, 3, 4))
    check_call("average", [af], {"axis": 1, "returned": True}, ulp=4)
    check_call("average", [af], {"axis": 1, "weights": [1.0, 2.0, 3.0], "returned": True}, ulp=4)


def test_unsupported_kwargs_fallback_and_errstate():
    a = numpy.array([[1.0, 2.0], [3.0, 4.0]], dtype="d")
    out = numpy.empty((2,), dtype="d")
    assert not numers.nansum._in_rust(ours(a), axis=1, out=out)
    assert not numers.nansum._in_rust(ours(a), initial=10.0)
    assert not numers.nansum._in_rust(ours(a), where=a > 1)
    assert not numers.nanvar._in_rust(ours(a), correction=1)
    assert not numers.nanvar._in_rust(ours(a), mean=2.0)
    assert not numers.nanpercentile._in_rust(ours(a), 50, interpolation="linear")

    out_np, out_nr = out.copy(), numers.empty_like(out)
    assert numers.nansum(ours(a), axis=1, out=out_nr) is out_nr
    numpy.testing.assert_array_equal(out_nr, numpy.nansum(a, axis=1, out=out_np))
    check_call("nansum", [a], {"initial": 10.0})
    check_call("nansum", [a], {"where": a > 1})
    check_call("nanvar", [a], {"correction": 1})

    # errstate overflow / invalid
    big = numpy.full(9, 1e308, dtype="d")
    for name in ("nansum", "nanprod", "nancumsum", "nancumprod", "cumulative_sum", "cumulative_prod"):
        with numers.errstate(all="raise"), pytest.raises(FloatingPointError):
            getattr(numers, name)(ours(big))
        with numers.errstate(all="ignore"):
            check_call(name, [big])
