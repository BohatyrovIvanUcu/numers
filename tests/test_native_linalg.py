"""Tests proving linalg and decompose operations run in numers' core on DynArrays."""

import numpy
import pytest

import numers
import numers.native as nn
from numers._numers import _linalg_by_core


def test_linalg_products_run_in_core():
    a = nn.arange(6.0).reshape(2, 3)
    b = nn.arange(6.0).reshape(3, 2)
    v = nn.arange(3.0)
    c3 = nn.arange(6.0).reshape(2, 3)

    assert _linalg_by_core("matmul", a, b)
    assert _linalg_by_core("matmul", a, v)
    assert _linalg_by_core("dot", a, b)
    assert _linalg_by_core("dot", v, v)
    assert _linalg_by_core("inner", a, a)
    assert _linalg_by_core("vdot", v, v)
    assert _linalg_by_core("outer", v, v)
    assert _linalg_by_core("cross", c3, c3)
    assert _linalg_by_core("linalg.matmul", a, b)
    assert _linalg_by_core("linalg.outer", v, v)
    assert _linalg_by_core("linalg.cross", c3, c3, axis=-1)

    out = nn.zeros((2, 2))
    assert _linalg_by_core("matmul", a, b, out=out)
    assert numpy.allclose(out.to_numpy(), a.to_numpy() @ b.to_numpy())
    out_dot = nn.zeros((2, 2))
    assert _linalg_by_core("dot", a, b, out=out_dot)
    assert numpy.allclose(out_dot.to_numpy(), a.to_numpy().dot(b.to_numpy()))

    # Subclasses stay NumPy's, complex falls back
    assert not _linalg_by_core("matmul", numpy.matrix([[1.0]]), numpy.matrix([[2.0]]))
    assert not _linalg_by_core("dot", a, a.to_numpy() + 1j)
    assert not _linalg_by_core("linalg.outer", a, v)


def test_linalg_wave2_runs_in_core():
    a = nn.array([[2.0, 1.0], [1.0, 3.0]])
    b = nn.array([[1.0, 2.0], [3.0, 4.0]])
    v = nn.array([1.0, 2.0])
    t4 = nn.asarray(numpy.eye(4).reshape(2, 2, 2, 2))

    assert _linalg_by_core("kron", a, b)
    assert _linalg_by_core("kron", 2, a)
    assert _linalg_by_core("tensordot", a, b, axes=1)
    assert _linalg_by_core("linalg.tensordot", a, b, axes=1)
    assert _linalg_by_core("vecdot", a, b)
    assert _linalg_by_core("linalg.vecdot", a, b, axis=0)
    assert _linalg_by_core("matvec", a, v)
    assert _linalg_by_core("vecmat", v, a)
    assert _linalg_by_core("einsum", "ij,jk->ik", a, b)
    assert _linalg_by_core("einsum", "ij,jk->ik", a, b, dtype=numpy.float64)
    assert _linalg_by_core("einsum_path", "ij,jk->ik", a, b)
    assert _linalg_by_core("cond", a)
    assert _linalg_by_core("linalg.diagonal", a, offset=0)
    assert _linalg_by_core("eig", a)
    assert _linalg_by_core("eigvals", a)
    assert _linalg_by_core("matrix_norm", a, ord="fro", keepdims=True)
    assert _linalg_by_core("matrix_power", a, 2)
    assert _linalg_by_core("matrix_power", a, -1)
    assert _linalg_by_core("linalg.matrix_transpose", a)
    assert _linalg_by_core("multi_dot", [a, b, a])
    assert _linalg_by_core("tensorinv", t4, 2)
    assert _linalg_by_core("tensorsolve", t4, a)
    assert _linalg_by_core("linalg.trace", a, offset=0)
    assert _linalg_by_core("vector_norm", v, ord=2)

    out_e = nn.zeros((2, 2))
    assert _linalg_by_core("einsum", "ij,jk->ik", a, b, out=out_e)
    assert numpy.allclose(out_e.to_numpy(), a.to_numpy() @ b.to_numpy())


def test_decompose_runs_in_core():
    a = nn.array([[2.0, 1.0], [1.0, 3.0]])
    b = nn.array([1.0, 2.0])

    for name, args, kwargs in [
        ("solve", (a, b), {}),
        ("inv", (a,), {}),
        ("det", (a,), {}),
        ("slogdet", (a,), {}),
        ("cholesky", (a,), {"upper": False}),
        ("eigh", (a,), {"UPLO": "L"}),
        ("eigvalsh", (a,), {"UPLO": "U"}),
        ("svd", (a,), {"full_matrices": True}),
        ("svdvals", (a,), {}),
        ("qr", (a,), {"mode": "reduced"}),
        ("lstsq", (a, b), {}),
        ("pinv", (a,), {}),
        ("matrix_rank", (a,), {}),
    ]:
        assert _linalg_by_core(name, *args, **kwargs), name

    # Int32 and float32 inputs run in the core too
    a32 = nn.asarray(numpy.eye(3, dtype=numpy.float32))
    ai = nn.asarray(numpy.eye(3, dtype=numpy.int32))
    assert _linalg_by_core("inv", a32) and _linalg_by_core("inv", ai)

    # Non-square / NaN / complex fall back cleanly
    assert not _linalg_by_core("inv", nn.ones((2, 3)))
    assert not _linalg_by_core("det", nn.array([[numpy.nan, 0.0], [0.0, 1.0]]))
    assert not _linalg_by_core("svd", a, hermitian=True)


def test_native_mode_linalg_results_are_ours():
    if not numers._NATIVE:
        pytest.skip("native-only output type check")
    a = nn.array([[2.0, 1.0], [1.0, 3.0]])
    b = nn.array([1.0, 2.0])
    for r in (
        a @ a,
        a.dot(a),
        numers.outer(b, b),
        numers.cross(nn.ones((2, 3)), nn.ones((2, 3))),
        numers.kron(a, a),
        numers.einsum("ij,jk->ik", a, a),
        numers.linalg.solve(a, b),
        numers.linalg.inv(a),
        numers.linalg.cholesky(a),
        numers.linalg.eigh(a).eigenvalues,
        numers.linalg.svd(a).S,
        numers.linalg.qr(a).Q,
        numers.linalg.eig(a).eigenvalues,
        numers.linalg.diagonal(a),
        numers.linalg.matrix_transpose(a),
    ):
        assert type(r) is nn.Array, type(r)
    assert type(numers.linalg.det(a)) is numpy.float64
    assert type(numers.linalg.matrix_rank(a)) is numpy.intp
