"""numpy.linalg: solve, inv, det and the decompositions."""

import os
import sys
import tracemalloc

import numpy
import pytest
from hypothesis import given, settings, strategies as st

import numers
from test_oracle import layouts, ours, outcome

DTYPES = ["d", "f", "q", "i", "?"]


def close(got, want, scale=1.0, floor=0.0):
    """Same type, shape and dtype; values within rounding of NumPy's."""
    if isinstance(want, tuple):
        assert type(got) is type(want) and len(got) == len(want)
        return [close(g, w, scale, floor) for g, w in zip(got, want)]
    assert type(got) is (numers.Array if numpy.ndim(want) else type(want)), (type(got), type(want))
    if not hasattr(want, "dtype"):
        assert got == want
        return
    assert got.dtype == want.dtype and numpy.shape(got) == numpy.shape(want)
    if want.dtype.kind != "f":
        numpy.testing.assert_array_equal(got, want)
        return
    tol = (1e-4 if want.dtype == "f" else 1e-10) * scale
    numpy.testing.assert_allclose(numpy.asarray(got), want, rtol=tol, atol=max(floor, tol * numpy.abs(want[numpy.isfinite(want)]).max(initial=numpy.finfo(want.dtype).tiny)))


@st.composite
def matrices(draw, square=True, dtypes=DTYPES):
    """Well conditioned, through any layout."""
    m = draw(st.integers(1, 6))
    n = m if square else draw(st.integers(1, 6))
    a = draw(layouts(draw(st.sampled_from(dtypes)), (m, n)))
    if a.dtype.kind == "f":
        a = numpy.nan_to_num(a, posinf=0, neginf=0).clip(-1, 1).astype(a.dtype)
    else:
        a = a % 3 - 1 if a.dtype != "?" else a
    if square:
        a = a + numpy.eye(m, dtype=a.dtype) * (3 * m)
    return a


def both(f, *args):
    (want, want_log), (got, got_log) = outcome(f, [numpy, *args]), outcome(f, [numers, *map(ours, args)])
    assert got_log == want_log
    return got, want


@settings(max_examples=300, deadline=None)
@given(a=matrices(), data=st.data())
def test_square(a, data):
    b = data.draw(layouts(data.draw(st.sampled_from(DTYPES)), data.draw(st.sampled_from([(len(a),), (len(a), 2)]))))
    b = numpy.nan_to_num(b, posinf=0, neginf=0).clip(-9, 9).astype(b.dtype) if b.dtype.kind == "f" else b
    close(*both(lambda np, a, b: np.linalg.solve(a, b), a, b))
    close(*both(lambda np, a: np.linalg.inv(a), a))
    close(*both(lambda np, a: np.linalg.det(a), a))
    close(*both(lambda np, a: np.linalg.slogdet(a), a))
    s = a.T @ a if a.dtype != "?" else a
    upper = data.draw(st.booleans())
    close(*both(lambda np, s: np.linalg.cholesky(s, upper=upper), s))
    close(*both(lambda np, s: np.linalg.eigvalsh(s, "U" if upper else "L"), s), scale=len(a))
    (w, v), (w2, _) = both(lambda np, s: np.linalg.eigh(s, UPLO="U" if upper else "L"), s)
    close(w, w2, scale=len(a))
    full = numpy.triu(s) + numpy.triu(s, 1).T if upper else numpy.tril(s) + numpy.tril(s, -1).T
    close(v @ numpy.diag(w) @ v.T, full.astype(w.dtype), scale=len(a) * 10)


@settings(max_examples=300, deadline=None)
@given(a=matrices(square=False), full=st.booleans())
def test_svd(a, full):
    close(*both(lambda np, a: np.linalg.svd(a, compute_uv=False), a), scale=10)
    close(*both(lambda np, a: np.linalg.svdvals(a), a), scale=10)
    (u, s, vh), want = both(lambda np, a: np.linalg.svd(a, full_matrices=full), a)
    assert type(want) is type(numers.linalg.svd(ours(a))) and [x.shape for x in want] == [u.shape, s.shape, vh.shape]
    k = len(s)
    close(u[:, :k] @ numpy.diag(s) @ vh[:k], a.astype(s.dtype), scale=100)
    close(u.T @ u, numpy.eye(u.shape[1], dtype=s.dtype), scale=100)
    mode = "complete" if full else "reduced"
    (q, r), want = both(lambda np, a: np.linalg.qr(a, mode=mode), a)
    assert type(want) is type(numers.linalg.qr(ours(a), mode)) and [x.shape for x in want] == [q.shape, r.shape]
    close(q @ r, a.astype(r.dtype), scale=100)
    close(q.T @ q, numpy.eye(q.shape[1], dtype=r.dtype), scale=100)
    assert (numpy.tril(r, -1) == 0).all()
    close(numers.linalg.qr(ours(a), mode="r"), numers.linalg.qr(ours(a))[1])
    close(*both(lambda np, a: np.linalg.matrix_rank(a), a))
    close(*both(lambda np, a: np.linalg.matrix_rank(a[:, :1] * [1, 2] if len(a.T) > 1 else a), a))
    # Both libraries are only as exact as the condition number allows.
    cond = numpy.linalg.cond(a.astype("d"))
    if cond > 1e8:
        return
    close(*both(lambda np, a: np.linalg.pinv(a), a), scale=1e3 * cond)
    b = a[:, 0] + 1
    for rcond, b in [(None, b), (0.1, numpy.stack([b, b + 1], 1))]:
        # Residuals of zero come out as rounding noise.
        close(*both(lambda np, a, b: np.linalg.lstsq(a, b, rcond=rcond), a, b), scale=1e3 * cond, floor=1e-9)


def test_errors_and_the_rest():
    """Errors as NumPy's; NumPy computes what we do not."""
    rng = numpy.random.default_rng(0)
    cases = [numpy.zeros((3, 3)), numpy.array([[1, 2], [2, 4]]), -numpy.eye(2), numpy.ones((2, 3)), numpy.ones(3),
             numpy.full((2, 2), numpy.nan), numpy.array([[numpy.inf, 0], [0, 1]]), numpy.zeros((0, 0)), rng.random((2, 3, 3)),
             numpy.eye(2, dtype="F"), numpy.eye(2, dtype="e"), [[1.0, 2], [3, 4]], numpy.eye(2).astype(">f8"),
             numpy.eye(120) * 1e3, numpy.diag([1e-39, 1]).astype("f"),
             # Singular to working precision: LAPACK says singular, faer gives 1e15s. NumPy decides.
             numpy.arange(1.0, 10).reshape(3, 3), numpy.arange(16.0).reshape(4, 4), numpy.ones((3, 3)), numpy.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]]),
             numpy.outer([1.0, 2, 3, 4], [1.0, 1, 2, 3]), numpy.full((2, 2), 3e38, "f"), numpy.array([[1.0, 1], [1, 1]])]
    for a in cases:
        for f in [lambda np, a: np.linalg.solve(a, np.ones(len(a))), lambda np, a: np.linalg.inv(a), lambda np, a: np.linalg.det(a),
                  lambda np, a: np.linalg.slogdet(a), lambda np, a: np.linalg.cholesky(a), lambda np, a: np.linalg.eigvalsh(a),
                  lambda np, a: np.linalg.svd(a, compute_uv=False), lambda np, a: np.linalg.eigh(a, UPLO="X"), lambda np, a: np.linalg.qr(a, mode="raw"),
                  lambda np, a: np.linalg.pinv(a), lambda np, a: np.linalg.matrix_rank(a), lambda np, a: np.linalg.lstsq(a, np.ones(len(a)))]:
            got, want = both(f, a)
            if isinstance(want, tuple) and type(want[0]) is type:
                assert got == want
            else:
                close(got, want)


def test_runs_in_rust():
    a = ours(numpy.eye(3) * 2)
    for dtype in DTYPES:
        a = ours(numpy.eye(3, dtype=dtype))
        for name in ["inv", "det", "slogdet", "cholesky", "eigh", "eigvalsh", "svd", "svdvals", "qr", "pinv", "matrix_rank"]:
            assert getattr(numers.linalg, name)._in_rust(a), (name, dtype)
        assert numers.linalg.solve._in_rust(a, a[0]) and numers.linalg.lstsq._in_rust(a, a)
    assert not numers.linalg.svd._in_rust(a, hermitian=True) and not numers.linalg.inv._in_rust(ours(numpy.ones((2, 2, 2))))


def test_big_and_threads():
    rng = numpy.random.default_rng(0)
    a = rng.standard_normal((300, 300))
    tasks = "/proc/self/task"  # Linux only
    threads = len(os.listdir(tasks)) if os.path.exists(tasks) else None
    close(*both(lambda np, a: np.linalg.solve(a, a[0]), a), scale=1e3)
    close(*both(lambda np, a: np.linalg.svd(a, compute_uv=False), a), scale=1e3)
    close(*both(lambda np, a: np.linalg.eigvalsh(a + a.T), a), scale=1e3)
    assert threads is None or len(os.listdir(tasks)) == threads


def test_nothing_leaks():
    a = ours(numpy.eye(3) * 2 + 0.5)
    b = ours(numpy.ones(3))

    def calls():
        for _ in range(200):
            np = numers.linalg
            np.solve(a, b), np.inv(a), np.det(a), np.slogdet(a), np.cholesky(a), np.eigh(a), np.eigvalsh(a)
            np.svd(a), np.svd(a, compute_uv=False), np.qr(a), np.qr(a, "r"), np.lstsq(a, b), np.pinv(a), np.matrix_rank(a)

    before = [sys.getrefcount(x) for x in (a, b)]
    tracemalloc.start()
    calls()
    start = tracemalloc.get_traced_memory()[0]
    calls()
    grown = tracemalloc.get_traced_memory()[0] - start
    tracemalloc.stop()
    assert [sys.getrefcount(x) for x in (a, b)] == before and grown < 10_000, grown
