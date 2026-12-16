"""Targeted tests for Wave 1a math ufuncs and functions against NumPy."""

import sys
import warnings

import numpy
import pytest

import numers
from numers._numers import _ran_in_rust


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


def check_array_or_scalar(got, want, ulp=0, zero_signs=True, check_flags=True):
    if isinstance(want, tuple):
        assert isinstance(got, tuple) and len(got) == len(want)
        for g, w in zip(got, want, strict=True):
            check_array_or_scalar(g, w, ulp=ulp, zero_signs=zero_signs, check_flags=check_flags)
        return
    if not isinstance(want, numpy.ndarray):
        assert type(got) is type(want)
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
            good = (g == w) | (numpy.isnan(g) & numpy.isnan(w)) | (abs(g - w) <= ulp * numpy.spacing(abs(w)))
        assert good.all(), f"{g[~good]} != {w[~good]}"
    if w.dtype.kind == "f" and zero_signs:
        nums = ~numpy.isnan(w)
        numpy.testing.assert_array_equal(numpy.signbit(g)[nums], numpy.signbit(w)[nums])


def check_call(np_fn, nr_fn, args, kwargs=None, ulp=0, zero_signs=True, check_warnings=True, check_flags=True):
    kwargs = kwargs or {}
    want, want_log = outcome(np_fn, args, kwargs)
    got, got_log = outcome(nr_fn, [ours(a) for a in args], kwargs)
    if check_warnings:
        assert got_log == want_log, f"{np_fn.__name__}: {got_log} != {want_log}"
    check_array_or_scalar(got, want, ulp=ulp, zero_signs=zero_signs, check_flags=check_flags)


def test_integer_ufuncs_fmod_gcd_lcm_bitwise_count():
    for dt in ("b", "B", "h", "H", "i", "I", "l", "L", "q", "Q"):
        a = numpy.array([0, 1, 7, 20, 127], dtype=dt)
        b = numpy.array([1, 3, 2, 30, 5], dtype=dt)
        if dt in "bhilq":
            a = numpy.array([-128 if dt == "b" else -20, -7, 0, 7, 20], dtype=dt)
            b = numpy.array([-1, 3, 0, -3, 30], dtype=dt)
        assert _ran_in_rust("gcd", a, b)
        assert _ran_in_rust("lcm", a, b)
        assert _ran_in_rust("bitwise_count", a)
        check_call(numpy.gcd, numers.gcd, [a, b])
        check_call(numpy.lcm, numers.lcm, [a, b])
        check_call(numpy.bitwise_count, numers.bitwise_count, [a])
        check_call(numpy.fmod, numers.fmod, [a, b])
    # Exact Rust execution for fmod without zero divisor, fallback on zero divisor
    a = numpy.array([-128, -7, 7], dtype=numpy.int8)
    b = numpy.array([-1, 3, -3], dtype=numpy.int8)
    assert _ran_in_rust("fmod", a, b)
    assert not _ran_in_rust("fmod", a, numpy.array([1, 0, 1], dtype=numpy.int8))


def test_float_ufuncs_heaviside_logaddexp_nextafter_spacing_float_power():
    for dt in ("f", "d"):
        a = numpy.array([-2.0, -0.0, 0.0, 0.5, 2.0, numpy.inf, -numpy.inf, numpy.nan], dtype=dt)
        b = numpy.array([0.5, 0.5, 0.25, -0.5, 2.0, -numpy.inf, numpy.inf, 1.0], dtype=dt)
        for name, fn_np, fn_nr, ulp in [
            ("heaviside", numpy.heaviside, numers.heaviside, 0),
            ("logaddexp", numpy.logaddexp, numers.logaddexp, 4),
            ("logaddexp2", numpy.logaddexp2, numers.logaddexp2, 4),
            ("nextafter", numpy.nextafter, numers.nextafter, 0),
            ("float_power", numpy.float_power, numers.float_power, 4),
        ]:
            assert _ran_in_rust(name, a, b)
            check_call(fn_np, fn_nr, [a, b], ulp=ulp)
            check_call(fn_np, fn_nr, [a[:, None], b[::2]], ulp=ulp)

        assert _ran_in_rust("spacing", a)
        check_call(numpy.spacing, numers.spacing, [a])
        mx = numpy.array([numpy.finfo(dt).max, -numpy.finfo(dt).max, -0.0, 0.0], dtype=dt)
        check_call(numpy.spacing, numers.spacing, [mx])

        assert _ran_in_rust("fmod", a[:5], b[:5])
        if sys.platform != "darwin":  # Apple's fmod of inf raises no flag, and NumPy's warns of nothing
            assert not _ran_in_rust("fmod", a, b)
        check_call(numpy.fmod, numers.fmod, [a, b])

    # float_power promotes ints and float32 to float64
    i = numpy.array([-2, 0, 3], dtype=numpy.int32)
    e = numpy.array([3, 0, -1], dtype=numpy.int32)
    assert _ran_in_rust("float_power", i, e)
    check_call(numpy.float_power, numers.float_power, [i, e], ulp=4)


def test_ldexp_divmod_frexp_modf():
    for dt in ("f", "d"):
        a = numpy.array([0.0, -0.0, 1.5, -0.5, 12.75, numpy.inf, -numpy.inf, numpy.nan], dtype=dt)
        exp_i32 = numpy.array([0, 2, -3, 10, 2000, 1, 1, 1], dtype=numpy.int32)
        exp_i64 = numpy.array([0, 2, -3, 10, 1 << 40, -(1 << 40), 1, 1], dtype=numpy.int64)
        assert _ran_in_rust("ldexp", a, exp_i32)
        assert _ran_in_rust("ldexp", a, exp_i64)
        check_call(numpy.ldexp, numers.ldexp, [a, exp_i32])
        check_call(numpy.ldexp, numers.ldexp, [a, exp_i64])

        assert _ran_in_rust("frexp", a)
        check_call(numpy.frexp, numers.frexp, [a])
        assert _ran_in_rust("modf", a)
        check_call(numpy.modf, numers.modf, [a])

        b = numpy.array([2.0, -2.0, 1.0, 0.5, 3.0, 2.0, 3.0, 1.0], dtype=dt)
        assert _ran_in_rust("divmod", a[:5], b[:5])
        if sys.platform != "darwin":
            assert not _ran_in_rust("divmod", a, b)
        check_call(numpy.divmod, numers.divmod, [a, b])
        # Zero divisor falls back to NumPy with matching warnings
        z = numpy.array([2.0, 0.0, 1.0, 0.5, 3.0, 2.0, 3.0, 1.0], dtype=dt)
        assert not _ran_in_rust("divmod", a, z)
        check_call(numpy.divmod, numers.divmod, [a, z])

    # Integer divmod, including MIN / -1 overflow fallback
    ia = numpy.array([-7, 7, -128, 20], dtype=numpy.int8)
    ib = numpy.array([3, -3, -1, 6], dtype=numpy.int8)
    assert _ran_in_rust("divmod", ia[:2], ib[:2])
    assert not _ran_in_rust("divmod", ia, ib)
    check_call(numpy.divmod, numers.divmod, [ia, ib])

    # out= and overlapping out= for 2-output ufuncs
    x = numpy.arange(1.0, 6.0)
    o1, o2 = numpy.empty_like(x), numpy.empty_like(x)
    assert _ran_in_rust("modf", x, out=(o1, o2))
    assert numers.modf(ours(x), out=(ours(o1), ours(o2))) is not None
    o1_np, o2_np = numpy.empty_like(x), numpy.empty_like(x)
    o1_nr, o2_nr = numers.empty_like(x), numers.empty_like(x)
    want_out = numpy.modf(x, out=(o1_np, o2_np))
    got_out = numers.modf(ours(x), out=(o1_nr, o2_nr))
    assert got_out[0] is o1_nr and got_out[1] is o2_nr
    check_array_or_scalar(got_out, want_out)
    # Overlapping output and input
    buf_np, buf_nr = x.copy(), numers.array(x.copy())
    r_np = numpy.modf(buf_np, out=(buf_np, numpy.empty_like(x)))
    r_nr = numers.modf(buf_nr, out=(buf_nr, numers.empty_like(x)))
    check_array_or_scalar(r_nr, r_np)

    # ldexp int16 -> float32 in Rust, int8 -> float16 fallback
    assert _ran_in_rust("ldexp", numpy.array([1, 2], numpy.int16), numpy.array([2, 3], numpy.int16))
    assert not _ran_in_rust("ldexp", numpy.array([1, 2], numpy.int8), numpy.array([2, 3], numpy.int8))
    check_call(numpy.ldexp, numers.ldexp, [numpy.array([1, 2], numpy.int8), numpy.array([2, 3], numpy.int8)])


def test_round_around_and_method():
    for dt in ("f", "d"):
        a = numpy.array([-1.5, -0.5, -0.0, 0.0, 0.5, 1.5, 12.345, numpy.inf, numpy.nan], dtype=dt)
        for dec in (0, 1, 2, -1, -2):
            assert numers.round._in_rust(ours(a), dec)
            assert numers.around._in_rust(ours(a), dec)
            check_call(numpy.round, numers.round, [a, dec])
            check_call(numpy.around, numers.around, [a, dec])
            check_call(lambda x, d=dec: x.round(d), lambda x, d=dec: x.round(d), [a])

    for dt in ("b", "B", "h", "H", "i", "I"):
        a = numpy.array([0, 5, 15, 25, 125], dtype=dt)
        for dec in (0, 2, -1):
            assert numers.round._in_rust(ours(a), dec)
            check_call(numpy.round, numers.round, [a, dec])

    # Overflow warning in round falls back cleanly to NumPy
    big = numpy.array([1e308, 1.0])
    assert not numers.round._in_rust(ours(big), 2)
    check_call(numpy.round, numers.round, [big, 2])


def test_isposinf_isneginf_nan_to_num():
    for dt in ("f", "d"):
        a = numpy.array([-numpy.inf, -1.0, -0.0, 0.0, 1.0, numpy.inf, numpy.nan], dtype=dt)
        assert numers.isposinf._in_rust(ours(a))
        assert numers.isneginf._in_rust(ours(a))
        check_call(numpy.isposinf, numers.isposinf, [a])
        check_call(numpy.isneginf, numers.isneginf, [a])

        assert numers.nan_to_num._in_rust(ours(a))
        check_call(numpy.nan_to_num, numers.nan_to_num, [a])
        check_call(numpy.nan_to_num, numers.nan_to_num, [a], {"nan": -9.0, "posinf": 99.0, "neginf": -99.0})

        # copy=False mutates in place and returns the same object
        p = a.copy()
        q = numers.array(a.copy())
        rp = numpy.nan_to_num(p, copy=False, nan=-1.0)
        rq = numers.nan_to_num(q, copy=False, nan=-1.0)
        assert rq is q
        check_array_or_scalar(rq, rp)

    ia = numpy.array([1, 2, 3], dtype=numpy.int32)
    assert numers.isposinf._in_rust(ours(ia))
    assert numers.nan_to_num._in_rust(ours(ia))
    check_call(numpy.isposinf, numers.isposinf, [ia])
    check_call(numpy.isneginf, numers.isneginf, [ia])
    check_call(numpy.nan_to_num, numers.nan_to_num, [ia])


def test_isclose_allclose_array_equal_array_equiv():
    for dt in ("f", "d"):
        a = numpy.array([1.0, 1e-9, numpy.inf, -numpy.inf, numpy.inf, numpy.nan, 1.0], dtype=dt)
        b = numpy.array([1.0 + 1e-7, 0.0, numpy.inf, -numpy.inf, -numpy.inf, numpy.nan, numpy.nan], dtype=dt)
        for eq_nan in (False, True):
            assert numers.isclose._in_rust(ours(a), ours(b), equal_nan=eq_nan)
            assert numers.allclose._in_rust(ours(a), ours(b), equal_nan=eq_nan)
            check_call(numpy.isclose, numers.isclose, [a, b], {"equal_nan": eq_nan}, check_flags=False)
            check_call(numpy.allclose, numers.allclose, [a, b], {"equal_nan": eq_nan})

    # Mixed int/float32 promotion matches NumPy
    i16 = numpy.array([1, 100000], dtype=numpy.int32)
    f32 = numpy.array([1.0, 100000.0 + 1.0], dtype=numpy.float32)
    check_call(numpy.isclose, numers.isclose, [i16, f32], check_flags=False)
    check_call(numpy.allclose, numers.allclose, [i16, f32])

    # array_equal & array_equiv
    x = numpy.array([[1.0, numpy.nan], [3.0, 4.0]])
    y = numpy.array([1.0, numpy.nan])
    assert numers.array_equal._in_rust(ours(x), ours(x), True)
    assert numers.array_equiv._in_rust(ours(x), ours(y))
    check_call(numpy.array_equal, numers.array_equal, [x, x], {"equal_nan": False})
    check_call(numpy.array_equal, numers.array_equal, [x, x], {"equal_nan": True})
    check_call(numpy.array_equal, numers.array_equal, [x, y])
    check_call(numpy.array_equiv, numers.array_equiv, [x[:1], y])
    check_call(numpy.array_equiv, numers.array_equiv, [x, y])


def test_sinc_i0_unwrap():
    for dt in ("f", "d"):
        a = numpy.array([-3.0, -0.5, -0.0, 0.0, 0.5, 1.0, 8.0, 8.5, 20.0], dtype=dt)
        assert numers.sinc._in_rust(ours(a))
        assert numers.i0._in_rust(ours(a))
        check_call(numpy.sinc, numers.sinc, [a], ulp=4)
        check_call(numpy.i0, numers.i0, [a], ulp=4)

        # Non-finite / overflow warnings match NumPy via fallback
        edge = numpy.array([0.0, numpy.inf, -numpy.inf, numpy.nan], dtype=dt)
        check_call(numpy.sinc, numers.sinc, [edge], ulp=4)
        check_call(numpy.i0, numers.i0, [edge], ulp=4)

    # unwrap
    phase = numpy.linspace(0.0, numpy.pi, 5)
    phase[3:] += numpy.pi
    assert numers.unwrap._in_rust(ours(phase))
    check_call(numpy.unwrap, numers.unwrap, [phase], ulp=4)

    grid = numpy.array([[0.0, 1.0, 2.0, -1.5], [1.0, 2.0, -2.0, 0.0]], dtype=numpy.float64)
    for ax in (0, 1, -1):
        assert numers.unwrap._in_rust(ours(grid), axis=ax, period=4.0)
        check_call(numpy.unwrap, numers.unwrap, [grid], {"axis": ax, "period": 4.0}, ulp=4)
    check_call(numpy.unwrap, numers.unwrap, [grid], {"discont": 3.0, "period": 4.0}, ulp=4)

    # Non-contiguous views and empty arrays
    v = grid[:, ::-1]
    assert numers.sinc._in_rust(ours(v))
    check_call(numpy.sinc, numers.sinc, [v], ulp=4)
    empty = numpy.zeros((0, 3), dtype=numpy.float64)
    check_call(numpy.unwrap, numers.unwrap, [empty])
    check_call(numpy.i0, numers.i0, [empty])
