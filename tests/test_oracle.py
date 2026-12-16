"""Ported functions must behave exactly like NumPy."""

import operator
import platform
import sys
import warnings

import numpy
import pytest
from hypothesis import given, settings, strategies as st
from hypothesis.extra import numpy as hnp

import numers
from functions import INPLACE, NUMBERS, OPERATORS, PORTED
from numers._numers import _ran_in_rust

BINARY = [name for name, p in PORTED.items() if p.inputs == 2]


def outcome(f, args):
    """The result, or the error, plus the warnings."""
    with warnings.catch_warnings(record=True) as log:
        warnings.simplefilter("always")
        try:
            r = f(*args)
        except Exception as e:
            r = (type(e), str(e))
    return r, [(w.category, str(w.message)) for w in log]


def ours(a):
    return numers.asarray(a) if type(a) is numpy.ndarray and a.ndim else a


def assert_close(got, want, ulp):
    if want.dtype == object:
        assert repr(got) == repr(want)
        return
    if ulp == 0 or want.dtype.kind != "f":
        numpy.testing.assert_array_equal(got, want, strict=True)
        return
    with numpy.errstate(all="ignore"):
        good = (got == want) | (numpy.isnan(got) & numpy.isnan(want)) | (abs(got - want) <= ulp * numpy.spacing(abs(want)))
    assert good.all(), f"{got[~good]} != {want[~good]}"


def machine_dependent(f, args):
    """With AVX-512, and only then, NumPy warns about powers like 0 ** -inf, which are exact."""
    return f in (numpy.power, operator.pow) and any(getattr(a, "dtype", None) in ("f", "d") and numpy.isinf(a).any() for a in args)


def numpy_answers_itself(f, args):
    """`numpy.float64(1.5) == a` with no loop for the pair: NumPy compares through its own 0-d array and
    makes the answer itself. Python asks an ndarray subclass first, numers.native.Array it does not."""
    if not (numers._NATIVE and f in (operator.eq, operator.ne) and isinstance(args[0], (numpy.generic, numpy.ndarray))
            and numpy.ndim(args[0]) == 0):
        return False
    try:
        numpy.equal(*args)
    except TypeError:  # no loop
        return True
    return False


def check(f, args, ulp=0, zero_signs=True):
    want, want_log = outcome(f, args)
    got, got_log = outcome(f, [ours(a) for a in args])
    where = f"{f} {[(a, getattr(a, 'dtype', type(a))) for a in args]}"
    if not machine_dependent(f, args):
        assert got_log == want_log, where
    if isinstance(want, tuple) and numpy.ndim(args[0]) == 0:
        # Python asks the subclass first, so a message may say "greater" instead of "less".
        assert got[0] is want[0], where
        return
    if not isinstance(want, numpy.ndarray):
        assert type(got) is type(want), where
        numpy.testing.assert_equal(got, want)
        return
    ours_type = numers.Array if want.ndim and not numpy_answers_itself(f, args) else numpy.ndarray
    assert type(got) is ours_type, where
    assert (got.dtype, got.dtype.char, got.shape) == (want.dtype, want.dtype.char, want.shape), where
    assert str(got.flags) == str(want.flags), where
    assert [s for s, n in zip(got.strides, got.shape) if n > 1] == [s for s, n in zip(want.strides, want.shape) if n > 1]
    got = numpy.asarray(got)
    assert_close(got, want, ulp)
    if want.dtype.kind == "f" and zero_signs:
        numbers = ~numpy.isnan(want)
        numpy.testing.assert_array_equal(numpy.signbit(got)[numbers], numpy.signbit(want)[numbers])


def check_named(name, args):
    p = PORTED[name]
    # NumPy itself is not consistent about maximum(0.0, -0.0): it depends on the position.
    check(p.function, args, p.ulp, zero_signs=not name.startswith(("max", "min", "fmax", "fmin")))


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
@settings(max_examples=150, deadline=None)
@given(data=st.data())
def test_arrays(name, data):
    n = PORTED[name].inputs
    dtypes = [data.draw(st.sampled_from(NUMBERS))] * n
    if data.draw(st.booleans()):
        dtypes = [data.draw(st.sampled_from(NUMBERS)) for _ in range(n)]
    shapes = data.draw(hnp.mutually_broadcastable_shapes(num_shapes=n, max_dims=4, min_side=0, max_side=4)).input_shapes
    check_named(name, [data.draw(layouts(d, s)) for d, s in zip(dtypes, shapes)])


SCALARS = [0, 1, -1, 2, 3, 255, 300, 2**31, 2**53 + 1, 2**63, 2**70, 0.5, 1.5, 2.0, -1.0, -0.0, 1e-46, 1e300, float("inf"),
           float("nan"), True, 1j, None, "x", [1, 2, 3], numpy.float64(1.5), numpy.float64(0.5), numpy.float32(1.5),
           numpy.float16(1.5), numpy.int8(3), numpy.uint64(3), numpy.longlong(3), numpy.bool(True), numpy.array(2.0)]


@pytest.mark.parametrize("name", BINARY)
def test_scalars_and_fallback(name):
    # 100 ** 2**31 takes forever with objects.
    objects = [] if "pow" in name or "shift" in name else ["O"]
    for dtype in [*NUMBERS, "e", "g", "D", ">f8", "M8[s]", "m8[s]", *objects]:
        for values in ([0, 1, 100], [1, 0, 1]):
            a = numpy.array(values, dtype=dtype)
            for scalar in SCALARS:
                check_named(name, [a, scalar])
                check_named(name, [scalar, a])


SPECIAL = [0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 2.0, -2.0, 3.0, 1e-310, -1e-310, 1e308, -1e308, 700.0, -750.0, 710.0, 1e-20, 1e20,
           float("inf"), float("-inf"), float("nan"), 2.5, 3.5, 1e16, 90.0, 180.0, 0.1]


@pytest.mark.parametrize("name", PORTED)
@pytest.mark.parametrize("dtype", "fd")
def test_special_values(name, dtype):
    if (name, dtype) == ("tan", "d") and sys.platform == "darwin" and platform.machine() == "arm64":
        pytest.xfail("NumPy's tan on macOS arm64 has warnings of its own")
    with numpy.errstate(all="ignore"):
        values = numpy.array(SPECIAL, dtype)
    if PORTED[name].inputs == 1:
        for v in values:
            check_named(name, [numpy.array([v])])
    else:
        for v in values:
            for w in values:
                check_named(name, [numpy.array([v]), numpy.array([w])])


@pytest.mark.parametrize("dtype", "fd")
@pytest.mark.parametrize("f", [operator.pow, operator.ipow, numpy.power])
def test_scalar_exponents(f, dtype):
    """NumPy computes some of them with other functions than pow."""
    exponents = [2, 2.0, 0.5, -1, -1.0, 0, 0.0, 1, 1.0, 3, True, numpy.float64(0.5), numpy.float64(2), numpy.float32(2),
                 numpy.int64(2), numpy.array(2.0), numpy.array(0.5), numpy.array([0.5]), numpy.array([[0.5], [3.0]], dtype)]
    big = 1e200 if dtype == "d" else 1e30
    for values in [[v] * n for v in (big, 1 / big, float("inf"), float("-inf"), 0.0, -0.0, -2.0, 3.0) for n in (1, 2, 9)]:
        for e in exponents:
            check(lambda b, e: f(b.copy(), e), [numpy.array(values, dtype), e], 4)


@pytest.mark.parametrize("name", PORTED)
def test_all_small_integers(name):
    f, n, *_ = PORTED[name]
    for dtype in "bB":
        a = numpy.arange(-128, 128).astype(dtype)
        check_named(name, [a] if n == 1 else [a[:, None], a])
        if n == 2 and "pow" not in name:
            check_named(name, [a[:, None], a[a != 0]])


@pytest.mark.parametrize("name", BINARY)
def test_odd_arrays(name):
    d = numpy.arange(3.0)
    record = numpy.zeros(3, dtype=[("x", "i1"), ("y", "f8")])
    for pair in [(d, d.astype("f")), (d, numpy.arange(4.0)), (d, numpy.array(1.0)), (numpy.array(1.0), numpy.array(2.0)),
                 (record["y"], d), (numpy.zeros((1,) * 9), d), (numpy.zeros((0, 3)), d),
                 (numpy.array([2, 0, 1], "u1").view("?"), numpy.zeros(3, "?"))]:
        if numers._NATIVE and any(x.ndim > 8 for x in pair):
            continue  # numers.native.Array keeps up to 8 dimensions; more stay numpy.ndarray
        check_named(name, pair)
        check_named(name, pair[::-1])


def test_big_arrays():
    rng = numpy.random.default_rng(0)
    a, b = rng.random(300_001), rng.integers(1, 100, 300_001)
    for name in ("add", "divide", "less", "exp", "floor_divide"):
        check_named(name, [a, b][: PORTED[name].inputs])


def same_size_as_earlier(dtype):
    """`long long` next to a 64-bit `long` (Linux), `long` next to a 32-bit `int` (Windows): NumPy
    has rules of its own for them with Python numbers, which NumPy keeps."""
    order = "bhilq" if dtype in "bhilq" else "BHILQ"
    return dtype in order and any(numpy.dtype(c).itemsize == numpy.dtype(dtype).itemsize for c in order[: order.index(dtype)])


@pytest.mark.parametrize("name", [n for n in PORTED if not n.startswith("ndarray")])
def test_runs_in_rust(name):
    _, n, dtypes, _ = PORTED[name]
    for dtype in dtypes:
        a = numpy.ones((3, 4), dtype) if name != "arctanh" else numpy.zeros((3, 4), dtype)
        for x in (a, a.T, a[::-1, ::2], a[:1], a[:, :1]):
            assert _ran_in_rust(name, *[x] * n), dtype
        if name == "power" and dtype in "fd":
            assert _ran_in_rust(name, a, 3) and not _ran_in_rust(name, a, 0.5)  # NumPy uses sqrt
        elif n == 2:
            assert _ran_in_rust(name, a, a[0]) and _ran_in_rust(name, a[0, 0], a)
            if dtype != "?" and not same_size_as_earlier(dtype):
                assert _ran_in_rust(name, a, 1) and _ran_in_rust(name, 1, a)
        with numpy.errstate(all="ignore"):
            result = PORTED[name].function(*[a] * n)
        assert _ran_in_rust(name, *[a] * n, out=numpy.empty_like(result))
    assert not _ran_in_rust(name, *[numpy.ones(3, "D")] * n)
    assert not _ran_in_rust(name, *[numpy.ones(3, "e")] * n)


def test_mixed_types_run_in_rust():
    i, f = numpy.ones(3, "i"), numpy.ones(3, "f")
    assert _ran_in_rust("add", i, f) and _ran_in_rust("multiply", i, 0.5) and _ran_in_rust("less", i, 0.5)
    assert _ran_in_rust("subtract", f, f.mean()) and _ran_in_rust("divide", i, i.sum()) and _ran_in_rust("add", i > 0, 1)


@pytest.mark.parametrize("name", INPLACE)
def test_in_place(name):
    f = getattr(operator, name)
    ulp = 4 if name == "ipow" else 0
    for dtype in [*NUMBERS, "e", "D"]:
        for other in [2, 300, 1.5, 0, -1, numpy.arange(6).astype(dtype), numpy.arange(6.0), numpy.arange(6), numpy.ones((2, 6)),
                      numpy.float64(2), "self", "reversed", "shifted"]:
            def run(wrap):
                base = wrap(numpy.arange(1, 8).astype(dtype))
                a = base[:6]
                b = {"self": a, "reversed": a[::-1], "shifted": base[1:]}.get(other) if isinstance(other, str) else other
                r, log = outcome(f, [a, b])
                return base, r if isinstance(r, tuple) else r is a, log

            (want, want_same, want_log), (got, got_same, got_log) = run(lambda x: x), run(ours)
            assert (got_same, got_log) == (want_same, want_log), (dtype, other)
            assert_close(numpy.asarray(got), want, ulp)


def test_out():
    for wrap in (ours, lambda x: x):
        a, plain, big = ours(numpy.arange(4.0)), numpy.empty(4), numpy.empty((2, 4))
        out = wrap(plain)
        assert numpy.sqrt(a, out=out) is out and numpy.sqrt(a, out) is out and (plain == [0, 1, 2**0.5, 3**0.5]).all()
        assert numpy.add(a, 1, out=wrap(big)).shape == (2, 4) and (big == [1, 2, 3, 4]).all()
        x = wrap(numpy.arange(5.0))
        numpy.add(x[1:], x[:-1], out=x[1:])
        assert x.tolist() == [0, 1, 3, 5, 7]
        numpy.negative(x[:-1], out=x[1:])
        assert x.tolist() == [0, 0, -1, -3, -5]
        x = wrap(numpy.arange(3.0))
        assert numpy.add(x, x[2:].reshape(()), out=x).tolist() == [2, 3, 4]
        with pytest.raises(TypeError):
            numpy.add(a, 1.5, out=wrap(numpy.empty(4, int)))
        frozen = wrap(numpy.empty(4))
        frozen.flags.writeable = False
        with pytest.raises(ValueError):
            numpy.sqrt(a, out=frozen)


def test_ufunc_methods_and_options():
    a, p = numers.arange(6.0).reshape(2, 3), numpy.arange(6.0).reshape(2, 3)
    for f in [lambda np, a: np.add.reduce(a), lambda np, a: np.add.reduce(a, axis=None), lambda np, a: np.add.accumulate(a, axis=1),
              lambda np, a: np.multiply.outer(a, a), lambda np, a: np.add.reduceat(a, [0, 1], axis=1),
              lambda np, a: np.sqrt(a, where=a > 2, out=np.zeros((2, 3))), lambda np, a: np.add(a, a, dtype="f"),
              lambda np, a: np.divmod(a, 2), lambda np, a: np.modf(a), lambda np, a: np.frexp(a), lambda np, a: np.add(a, a, order="F"),
              lambda np, a: np.modf(a, out=(None, np.empty((2, 3)))), lambda np, a: np.isnan(a, casting="no")]:
        got, want = f(numers, a), f(numpy, p)
        for g, w in zip(got, want, strict=True) if isinstance(want, tuple) else [(got, want)]:
            assert type(g) is (numers.Array if type(w) is numpy.ndarray else type(w))
            numpy.testing.assert_array_equal(g, w, strict=True)
    b = a.copy()
    numpy.add.at(b, 0, 1)
    assert b.tolist() == [[1, 2, 3], [3, 4, 5]]


def test_errstate_for_functions():
    zero, big = numers.zeros(2), numers.array([1e308, 1])
    with pytest.warns(RuntimeWarning, match="divide by zero encountered in log"):
        numers.log(zero)
    with pytest.warns(RuntimeWarning, match="invalid value encountered in divide"):
        zero / zero
    with numers.errstate(all="raise"), pytest.raises(FloatingPointError, match="overflow encountered in multiply"):
        big * 10
    log = []
    with numers.errstate(over="call", call=lambda kind, flag: log.append(kind)):
        big * 10
    assert log == ["overflow"]


def test_table_is_complete():
    assert set(OPERATORS.values()) <= set(PORTED)
