"""Products of vectors and matrices. Sums of floats may differ from OpenBLAS in the last bits."""

import operator
import platform
import sys
import types

import numpy
import pytest
from hypothesis import given, settings, strategies as st
from hypothesis.extra import numpy as hnp

import numers
from functions import FLOATS, INTS, NUMBERS
from test_oracle import ours, outcome

# NumPy's matrix products on macOS arm64 use Accelerate, which warns about underflow and overflow by
# rules of its own.
ACCELERATE = pytest.mark.xfail(sys.platform == "darwin" and platform.machine() == "arm64", reason="Accelerate's warnings")

PRODUCTS = ["matmul", "dot", "inner", "vdot", "outer", "cross"]
VALUES = [0.0, 1.0, -2.0, 0.5, 3.25, 2**-10, -7.125]  # exact in float32, as hypothesis requires
SPECIAL = [*VALUES, float("nan"), float("inf"), -float("inf")]


def compare(f, args, bound=0.0, exact=False):
    """`f(np, *args)` with both libraries. `bound` limits the error of every element."""
    (want, want_log), (got, got_log) = outcome(f, [numpy, *args]), outcome(f, [numers, *map(ours, args)])
    where = f"{[(a, getattr(a, 'dtype', '')) for a in args]}"
    if got_log != want_log:
        # OpenBLAS fills up blocks with zeros, and inf * 0 makes NumPy warn although nothing is invalid.
        assert not got_log and all("invalid value" in text for _, text in want_log), where
        assert not numpy.isnan(got).any() or any(numpy.isnan(a).any() for a in args), where
    if isinstance(want, tuple):
        assert got == want, where
        return
    assert type(got) is (numers.Array if numpy.ndim(want) else type(want)), where
    if numpy.ndim(want):
        assert (got.dtype.char, got.shape, got.strides) == (want.dtype.char, want.shape, want.strides), where
    got, want = numpy.asarray(got), numpy.asarray(want)
    if exact or want.dtype.kind != "f":
        numpy.testing.assert_array_equal(got, want, err_msg=where)
        return
    with numpy.errstate(all="ignore"):
        good = (got == want) | (numpy.isnan(got) & numpy.isnan(want)) | (abs(got - want) <= bound * numpy.finfo(want.dtype).eps)
        if len(args) == 2 and any(numpy.isnan(a).any() and (b == 0).any() for a, b in [args, args[::-1]]):
            good |= numpy.isnan(got)  # OpenBLAS skips factors of 0, even if the other one is NaN
    assert good.all(), f"{where}: {got} != {want}"


def bound(*args):
    """Far above the error of any order of adding, far below anything that matters."""
    with numpy.errstate(all="ignore"):
        # In float64: abs of the smallest int32 is still negative.
        big = [numpy.abs(numpy.where(numpy.isfinite(a), a, 0).astype("d")).max(initial=1) for a in args]
    return 4 * max(a.size for a in args) * big[0] * big[-1]


@st.composite
def arrays(draw, dtype, shape, values=SPECIAL):
    """An array of this shape, reached through some transposition, step or flip."""
    perm = draw(st.permutations(range(len(shape))))
    steps = [draw(st.sampled_from([1, 1, 2, -1])) for _ in shape]
    inner = [0] * len(shape)
    for i, p in enumerate(perm):
        inner[i] = shape[p] * abs(steps[p])
    a = draw(hnp.arrays(dtype, tuple(inner), elements=st.sampled_from(values) if dtype in FLOATS else None))
    return a.transpose(numpy.argsort(perm))[tuple(slice(None, None, s) for s in steps)]


def dtypes(data):
    one = data.draw(st.sampled_from(NUMBERS))
    return (one, one) if data.draw(st.booleans()) else (one, data.draw(st.sampled_from(NUMBERS)))


@pytest.mark.parametrize("f", [lambda np, a, b: a @ b, lambda np, a, b: np.matmul(a, b)])
@settings(max_examples=600, deadline=None)
@given(data=st.data())
def test_matmul(f, data):
    shapes = data.draw(hnp.mutually_broadcastable_shapes(signature="(m?,k),(k,n?)->(m?,n?)", max_dims=2, min_side=0, max_side=5))
    a, b = [data.draw(arrays(d, s)) for d, s in zip(dtypes(data), shapes.input_shapes)]
    compare(f, [a, b], bound(a, b))


@pytest.mark.parametrize("name", ["dot", "inner", "vdot", "outer", "method"])
@settings(max_examples=400, deadline=None)
@given(data=st.data())
def test_dot_and_relatives(name, data):
    side = st.sampled_from([1, 2, 3, 9, 0])
    k = data.draw(side)
    a = [data.draw(side), k] if data.draw(st.booleans()) else [k]
    b = [data.draw(side), k] if data.draw(st.booleans()) else [k]
    if name in ("dot", "method"):
        b.reverse()
    a, b = [data.draw(arrays(d, s)) for d, s in zip(dtypes(data), (a, b))]
    f = (lambda np, a, b: a.dot(b)) if name == "method" else (lambda np, a, b: getattr(np, name)(a, b))
    compare(f, [a, b], bound(a, b), exact=name == "outer")


@settings(max_examples=500, deadline=None)
@given(data=st.data())
def test_cross(data):
    shapes = data.draw(hnp.mutually_broadcastable_shapes(num_shapes=2, max_dims=2, min_side=0, max_side=4)).input_shapes
    a, b = [data.draw(arrays(d, (*s, 3))) for d, s in zip(dtypes(data), shapes)]
    compare(lambda np, a, b: np.cross(a, b), [a, b], exact=True)


@settings(max_examples=800, deadline=None)
@given(data=st.data())
def test_norm(data):
    shape = data.draw(hnp.array_shapes(min_dims=1, max_dims=3, min_side=0, max_side=5))
    a = data.draw(arrays(data.draw(st.sampled_from(NUMBERS)), shape))
    axes = [st.none(), st.integers(-len(shape), len(shape)), st.tuples(*[st.integers(-len(shape), len(shape) - 1)] * 2)]
    kwargs = {"axis": data.draw(st.one_of(axes))} if data.draw(st.booleans()) else {}
    if data.draw(st.booleans()):
        kwargs["keepdims"] = data.draw(st.booleans())
    if data.draw(st.integers(0, 4)) == 0:
        kwargs["ord"] = data.draw(st.sampled_from([None, 1, 2, "fro", float("inf")]))
    compare(lambda np, a: np.linalg.norm(a, **kwargs), [a], bound(a))


@pytest.mark.parametrize("dtype", [*FLOATS, "l", "b", "?"])
@pytest.mark.parametrize("m, k, n", [(1, 300, 1), (70, 33, 1), (1, 33, 70), (17, 9, 23), (64, 64, 64), (129, 300, 65), (300, 2, 300)])
def test_large(dtype, m, k, n):
    rng = numpy.random.default_rng(0)
    for a, b in [(rng.random((m, k)), rng.random((k, n))), (rng.random((k, m)).T, rng.random((n, k)).T)]:
        a, b = (a * 100).astype(dtype), (b * 100).astype(dtype)
        compare(lambda np, a, b: a @ b, [a, b], 100 * 100 * 4 * k)
        compare(lambda np, a, b: np.dot(a, b), [a, b], 100 * 100 * 4 * k)
        if n == 1:
            compare(lambda np, a, b: a @ b, [a, b[:, 0]], 100 * 100 * 4 * k)
            compare(lambda np, a, b: b @ a, [a.T, b[:, 0]], 100 * 100 * 4 * k)


@ACCELERATE
def test_warnings():
    big, inf = numpy.full((3, 3), 1e200), numpy.array([[float("inf"), 0, 0], [0, 1, 0], [0, 0, 1]])
    tiny = numpy.full((3, 3), 1e-200)
    for a, b in [(big, big), (inf, numpy.zeros((3, 3))), (tiny, tiny)]:
        for under in ("ignore", "warn"):
            with numpy.errstate(under=under):
                for name in PRODUCTS:
                    compare(lambda np, a, b: getattr(np, name)(a, b), [a, b], exact=True)
                compare(lambda np, a, b: np.dot(a, b), [a[0], b[0]], exact=True)
                compare(lambda np, a: np.linalg.norm(a), [a], exact=True)
                compare(lambda np, a: np.linalg.norm(a, axis=0), [a], exact=True)
    with numpy.errstate(all="raise"), pytest.raises(FloatingPointError, match="matmul"):
        ours(big) @ ours(big)


def test_zeros_that_fill_up_blocks_do_not_warn():
    for n in range(2, 40):
        a = numpy.full((n, n), numpy.inf)
        for dtype in FLOATS:
            compare(lambda np, a: a @ a, [a.astype(dtype)], exact=True)


def test_out():
    """The same numbers as without `out`, also if it overlaps with an input."""
    rng = numpy.random.default_rng(0)
    for n in (3, 20):
        a, b = (ours(rng.random((n, n))) for _ in "ab")
        want = a @ b
        for f in [
            lambda x: numpy.matmul(a, x, out=x), lambda x: numers.dot(a, x, out=x), lambda x: numers.dot(a, x, x),
            lambda x: a.dot(x, out=x), lambda x: a.dot(x, x), lambda x: numpy.matmul(a, x, x),
        ]:
            x = b.copy()
            assert f(x) is x and (x == want).all()
        x = a.copy()
        y = x
        x @= b
        assert x is y and (x == want).all()
    a, v = numpy.arange(9.0).reshape(3, 3), numpy.arange(3.0)
    for f in [
        lambda np, a, v, out: np.matmul(a, a, out=out), lambda np, a, v, out: np.dot(a, a, out=out),
        lambda np, a, v, out: a.dot(a, out), lambda np, a, v, out: np.dot(a, v, out), lambda np, a, v, out: np.dot(v, v, out=out),
        lambda np, a, v, out: operator.imatmul(out, a), lambda np, a, v, out: operator.imatmul(out, v),
    ]:
        for make in [
            lambda: numpy.zeros((3, 3)), lambda: numpy.zeros((3, 3), "f"), lambda: numpy.zeros((3, 3), order="F"),
            lambda: numpy.zeros((2, 3)), lambda: numpy.zeros(3), lambda: numpy.zeros((4, 3, 3)), lambda: numpy.zeros((3, 6))[:, ::2],
            lambda: numpy.zeros((3, 3), "l"), lambda: numpy.zeros(()), lambda: numpy.frombuffer(bytes(72)).reshape(3, 3),
        ]:
            theirs, mine = make(), make()
            (want, log), (got, got_log) = outcome(f, [numpy, a, v, theirs]), outcome(f, [numers, ours(a), ours(v), ours(mine)])
            assert log == got_log
            assert isinstance(got, tuple) == isinstance(want, tuple), (want, got)
            numpy.testing.assert_equal(got, want)
            numpy.testing.assert_array_equal(mine, theirs)


@ACCELERATE
@pytest.mark.parametrize("n", [3, 8])
@pytest.mark.parametrize("value, kind", [(1e-200, "under"), (1e200, "over")])
def test_errors_with_out(n, value, kind):
    a = numpy.full((n, n), value)
    with numpy.errstate(**{kind: "raise"}):
        for f in [
            lambda np, a: np.matmul(a, a, out=np.zeros((n, n))), lambda np, a: np.dot(a, a, out=np.zeros((n, n))),
            lambda np, a: np.dot(a, a, np.zeros((n, n))), lambda np, a: a.dot(a, out=np.zeros((n, n))),
            lambda np, a: operator.imatmul(a.copy(), a), lambda np, a: a @ a, lambda np, a: np.dot(a[0], a[0]),
        ]:
            want, got = outcome(f, [numpy, a]), outcome(f, [numers, ours(a)])
            assert isinstance(want[0], tuple) and isinstance(got[0], tuple), (want, got)
            assert want == got and want[0][0] is FloatingPointError


def test_zero_times_nan_is_nan():
    zero, nan = ours(numpy.zeros(1, "f")), ours(numpy.full((1, 2), numpy.nan, "f"))
    assert numpy.isnan(numers.dot(zero, nan)).all() and numpy.isnan(zero @ nan).all()


def test_symmetric():
    for n, k in [(3, 5), (50, 7), (130, 400)]:
        a = numers.asarray(numpy.random.default_rng(0).random((n, k)))
        assert (a @ a.T == (a @ a.T).T).all()


def test_numpy_does_the_rest():
    a, v = numpy.arange(6.0).reshape(2, 3), numpy.arange(3.0)
    for f in [
        lambda np, a, v: a @ a, lambda np, a, v: a @ 2, lambda np, a, v: np.dot(a, a), lambda np, a, v: np.dot(a, 2),
        lambda np, a, v: np.cross(a, a[:, :2]), lambda np, a, v: np.cross(a.T, a.T, axis=0), lambda np, a, v: np.outer(a, v),
        lambda np, a, v: [1.0, 2.0] @ a, lambda np, a, v: a @ [1.0, 2.0, 3.0], lambda np, a, v: np.dot(a[None], a.T),
        lambda np, a, v: a @ (v + 1j), lambda np, a, v: a.astype(object) @ v, lambda np, a, v: np.inner(a[None], a),
        lambda np, a, v: np.linalg.norm(a, 2), lambda np, a, v: np.linalg.norm(a, ord=1, axis=1), lambda np, a, v: a.dot(b=v),
        lambda np, a, v: np.linalg.norm([3.0, 4.0]), lambda np, a, v: np.cross([1, 0, 0], v), lambda np, a, v: np.vdot(a, a),
        lambda np, a, v: np.matmul(a, v, out=np.empty(2)), lambda np, a, v: np.dot(a, v, out=np.empty(2)),
        lambda np, a, v: np.matmul(a, a, axes=[(0, 1), (1, 0), (0, 1)]), lambda np, a, v: np.linalg.norm(a[0, 0]),
    ]:
        compare(f, [a, v], 100)
    b = ours(numpy.eye(3))
    b @= ours(numpy.full((3, 3), 2.0))
    assert type(b) is numers.Array and (b == 2).all()


@pytest.mark.parametrize("dtype", [*INTS, *FLOATS])
def test_runs_in_rust(dtype):
    a, v = numers.ones((3, 3), dtype), numers.ones(3, dtype)
    for name in PRODUCTS[1:]:
        assert getattr(numers, name)._in_rust(v, v)
        if name in ("dot", "inner", "cross"):
            assert getattr(numers, name)._in_rust(a, a)
    assert numers.linalg.norm._in_rust(a) and numers.linalg.norm._in_rust(a, axis=1, keepdims=True)
    assert isinstance(numers.Array.dot, types.MethodDescriptorType)


def test_results_are_not_leaked():
    import sys

    a = numers.ones((3, 3))
    before = sys.getrefcount(a)
    for _ in range(100):
        a @ a, a.dot(a), numers.cross(a, a), numers.outer(a[0], a[0]), numers.linalg.norm(a), operator.matmul(a, a[0]), a[0] @ a[0]
    assert sys.getrefcount(a) == before