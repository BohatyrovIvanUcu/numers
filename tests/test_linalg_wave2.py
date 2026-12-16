"""Targeted tests for Wave 2 linear algebra and tensor contraction functions."""

import warnings

import numpy
import pytest

import numers
from numers._numers import _ran_in_rust


def ours(a):
    if isinstance(a, tuple):
        return tuple(ours(x) for x in a)
    if isinstance(a, list):
        return [ours(x) for x in a]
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


def check_result(got, want, rtol=1e-10, atol=1e-12):
    if isinstance(want, tuple):
        if len(want) == 2 and isinstance(want[0], type) and issubclass(want[0], Exception):
            assert isinstance(got, tuple) and got[0] is want[0], (got, want)
            return
        assert type(got) is type(want) and len(got) == len(want), (type(got), type(want))
        for g, w in zip(got, want, strict=True):
            check_result(g, w, rtol=rtol, atol=atol)
        return
    if not isinstance(want, numpy.ndarray):
        if isinstance(want, (numpy.floating, numpy.integer, numpy.bool_)):
            assert type(got) is type(want), f"{type(got)} != {type(want)}"
            assert got.dtype == want.dtype
            if want.dtype.kind == "f":
                tol = 1e-4 if want.dtype == numpy.float32 else rtol
                numpy.testing.assert_allclose(got, want, rtol=tol, atol=atol)
            else:
                assert got == want
            return
        assert type(got) is type(want), f"{type(got)} != {type(want)}"
        assert got == want
        return
    expected_type = numers.Array if want.ndim or numers._NATIVE else numpy.ndarray  # native 0-d: numers' own
    assert type(got) is expected_type, f"{type(got)} != {expected_type}"
    assert (got.dtype, got.shape) == (want.dtype, want.shape)
    if want.dtype.kind in ("f", "c"):
        tol = 1e-4 if want.dtype in (numpy.float32, numpy.complex64) else rtol
        numpy.testing.assert_allclose(numpy.asarray(got), want, rtol=tol, atol=atol)
    else:
        numpy.testing.assert_array_equal(numpy.asarray(got), want)


def check_call(np_fn, nr_fn, args, kwargs=None, rtol=1e-10, atol=1e-12):
    kwargs = kwargs or {}
    want, want_log = outcome(np_fn, args, kwargs)
    got, got_log = outcome(nr_fn, [ours(a) for a in args], kwargs)
    assert got_log == want_log, f"{got_log} != {want_log}"
    check_result(got, want, rtol=rtol, atol=atol)
    return got, want


def test_top_level_kron_tensordot_vecdot_matvec_vecmat():
    a = numpy.array([[1, 2], [3, 4]], dtype=numpy.int64)
    b = numpy.array([[0, 5], [6, 7]], dtype=numpy.int64)
    assert numers.kron._in_rust(ours(a), ours(b))
    check_call(numpy.kron, numers.kron, [a, b])
    check_call(numpy.kron, numers.kron, [numpy.array([1.0, 2.0], dtype=numpy.float32), a.astype(numpy.float32)])
    check_call(numpy.kron, numers.kron, [numpy.array(2), numpy.array(3)])
    check_call(numpy.kron, numers.kron, [numpy.array([True, False]), numpy.array([True, True])])

    t1 = numpy.arange(24.0).reshape(2, 3, 4)
    t2 = numpy.arange(20.0).reshape(4, 5)
    assert numers.tensordot._in_rust(ours(t1), ours(t2), axes=([2], [0]))
    check_call(numpy.tensordot, numers.tensordot, [t1, t2], {"axes": ([2], [0])})
    check_call(numpy.tensordot, numers.tensordot, [numpy.arange(6.0).reshape(2, 3), numpy.arange(6.0).reshape(2, 3)])
    check_call(numpy.tensordot, numers.tensordot, [numpy.array([1.0, 2.0]), numpy.array([3.0, 4.0])], {"axes": 1})
    check_call(numpy.tensordot, numers.tensordot, [numpy.array([1, 2]), numpy.array([3, 4])], {"axes": 0})
    check_call(numpy.tensordot, numers.tensordot, [t1.transpose(2, 0, 1), t2.T], {"axes": (0, 1)})

    v1 = numpy.arange(6.0).reshape(2, 3)
    v2 = numpy.array([1.0, 2.0, 3.0])
    assert _ran_in_rust("vecdot", ours(v1), ours(v2))
    check_call(numpy.vecdot, numers.vecdot, [v1, v2])
    check_call(numpy.vecdot, numers.vecdot, [numpy.array([1.0, 2.0]), numpy.array([3.0, 4.0])])
    check_call(numpy.vecdot, numers.vecdot, [numpy.array([True, False]), numpy.array([True, True])])
    check_call(numpy.vecdot, numers.vecdot, [v1.T, v1.T], {"axis": 0})
    out_vd = numpy.empty(2)
    out_vd_nr = ours(out_vd.copy())
    assert _ran_in_rust("vecdot", ours(v1), ours(v2), out=out_vd_nr)
    numpy.vecdot(v1, v2, out=out_vd)
    numers.vecdot(ours(v1), ours(v2), out=out_vd_nr)
    numpy.testing.assert_allclose(numpy.asarray(out_vd_nr), out_vd)

    m = numpy.arange(12.0).reshape(2, 2, 3)
    vec = numpy.array([1.0, 2.0, 3.0])
    assert _ran_in_rust("matvec", ours(m), ours(vec))
    check_call(numpy.matvec, numers.matvec, [m, vec])
    out_mv = numpy.empty((2, 2))
    out_mv_nr = ours(out_mv.copy())
    assert _ran_in_rust("matvec", ours(m), ours(vec), out=out_mv_nr)
    numpy.matvec(m, vec, out=out_mv)
    numers.matvec(ours(m), ours(vec), out=out_mv_nr)
    numpy.testing.assert_allclose(numpy.asarray(out_mv_nr), out_mv)

    w = numpy.array([1.0, 2.0])
    assert _ran_in_rust("vecmat", ours(w), ours(m))
    check_call(numpy.vecmat, numers.vecmat, [w, m])
    out_vm = numpy.empty((2, 3))
    out_vm_nr = ours(out_vm.copy())
    assert _ran_in_rust("vecmat", ours(w), ours(m), out=out_vm_nr)
    numpy.vecmat(w, m, out=out_vm)
    numers.vecmat(ours(w), ours(m), out=out_vm_nr)
    numpy.testing.assert_allclose(numpy.asarray(out_vm_nr), out_vm)


def test_einsum_and_einsum_path():
    a = numpy.arange(6.0).reshape(2, 3)
    b = numpy.arange(12.0).reshape(3, 4)
    c = numpy.arange(8.0).reshape(4, 2)

    assert numers.einsum._in_rust("ij,jk,kl->il", ours(a), ours(b), ours(c), optimize=True)
    check_call(numpy.einsum, numers.einsum, ["ij,jk,kl->il", a, b, c], {"optimize": True})
    check_call(numpy.einsum, numers.einsum, ["ij,jk->ik", a, b], {"optimize": "optimal"})
    check_call(numpy.einsum, numers.einsum, ["ij,jk", a, b])
    check_call(numpy.einsum, numers.einsum, ["ii->", numpy.arange(9.0).reshape(3, 3)])
    check_call(numpy.einsum, numers.einsum, ["ii->i", numpy.arange(9.0).reshape(3, 3)])
    check_call(numpy.einsum, numers.einsum, ["ij->ji", a])
    check_call(numpy.einsum, numers.einsum, ["i,i->", numpy.array([1, 2, 3]), numpy.array([4, 5, 6])])
    check_call(numpy.einsum, numers.einsum, ["...ij,...jk->...ik", numpy.ones((2, 2, 3)), numpy.ones((1, 3, 4))])
    check_call(numpy.einsum, numers.einsum, ["ij,jk->ik", a.astype(numpy.int32), b.astype(numpy.int32)], {"dtype": numpy.float64})
    check_call(numpy.einsum, numers.einsum, [a, [0, 1], b, [1, 2], [0, 2]])
    check_call(numpy.einsum, numers.einsum, [a, [0, 1], b, [1, 2]])

    out_e = numpy.empty((2, 4))
    out_e_nr = ours(out_e.copy())
    assert numers.einsum._in_rust("ij,jk->ik", ours(a), ours(b), out=out_e_nr)
    numpy.einsum("ij,jk->ik", a, b, out=out_e)
    numers.einsum("ij,jk->ik", ours(a), ours(b), out=out_e_nr)
    numpy.testing.assert_allclose(numpy.asarray(out_e_nr), out_e)

    assert numers.einsum_path._in_rust("ij,jk,kl->il", ours(a), ours(b), ours(c))
    p_nr, s_nr = numers.einsum_path("ij,jk,kl->il", ours(a), ours(b), ours(c))
    p_np, _ = numpy.einsum_path("ij,jk,kl->il", a, b, c)
    assert p_nr[0] == "einsum_path" and len(p_nr) == len(p_np) == 3
    assert isinstance(s_nr, str) and "ij,jk,kl->il" in s_nr
    p_inter, _ = numers.einsum_path(ours(a), [0, 1], ours(b), [1, 2], [0, 2])
    assert p_inter == ["einsum_path", (0, 1)]


def test_einsum_labels_paths_and_layout():
    a, b = numpy.ones((2, 3)), numpy.ones((3, 4))
    with pytest.raises(ValueError):
        numers.einsum(ours(a), [0, 52], ours(b), [52, 2], [0, 2])
    # The paths NumPy's own tests expect, a size per letter.
    sizes = dict(zip("abcdefghij", [2, 3, 4, 5, 4, 3, 2, 6, 5, 4]))
    for eq in ["chd,bde,agbc,hiad,bdi,cgh,agdb", "dcc,fce,ea,dbf->ab", "dd,fb,be,cdb->cef"]:
        ops = [numpy.ones([sizes[c] for c in term]) for term in eq.split("->")[0].split(",")]
        for opt in ["greedy", "optimal"]:
            assert numers.einsum_path._in_rust(eq, *ours(ops), optimize=opt)
            assert numers.einsum_path(eq, *ours(ops), optimize=opt)[0] == numpy.einsum_path(eq, *ops, optimize=opt)[0]
    # A path can end in a step of more than two operands.
    x = numpy.arange(4.0)
    check_call(numpy.einsum, numers.einsum, ["a,a,a,a->a", x, x, x, x], {"optimize": True})
    # Order "K" follows the layout of the operands, "A" gives F only if they all are.
    f, g, c = numpy.ones((2, 3, 5), order="F"), numpy.ones((4, 3), order="F"), numpy.ones((4, 3))
    for x, y in [(f, g), (f, c), (numpy.ascontiguousarray(f), c)]:
        for order in "KACF":
            args = ("...ft,mf->...mt", ours(x), ours(y))
            assert numers.einsum._in_rust(*args, order=order, optimize=True)
            got = numers.einsum(*args, order=order)
            want = numpy.einsum("...ft,mf->...mt", x, y, order=order)
            assert got.strides == want.strides, (order, got.strides, want.strides)


def test_linalg_eig_and_eigvals():
    rng = numpy.random.default_rng(42)
    sym = numpy.array([[2.0, 1.0], [1.0, 3.0]])
    rot = numpy.array([[0.0, -1.0], [1.0, 0.0]])
    batch = numpy.stack([sym, rot])

    for mat in [sym, sym.astype(numpy.float32), rot, rot.astype(numpy.float32), batch, rng.standard_normal((3, 3)), numpy.zeros((0, 0))]:
        assert numers.linalg.eig._in_rust(ours(mat))
        assert numers.linalg.eigvals._in_rust(ours(mat))

        got_res = numers.linalg.eig(ours(mat))
        want_res = numpy.linalg.eig(mat)
        assert type(got_res) is type(want_res)
        assert got_res._fields == ("eigenvalues", "eigenvectors")
        assert got_res.eigenvalues.shape == want_res.eigenvalues.shape
        assert got_res.eigenvectors.shape == want_res.eigenvectors.shape
        assert got_res.eigenvalues.dtype == want_res.eigenvalues.dtype
        assert got_res.eigenvectors.dtype == want_res.eigenvectors.dtype

        if mat.size > 0:
            # Verify A @ v = v * w across all slices
            w = numpy.asarray(got_res.eigenvalues)
            v = numpy.asarray(got_res.eigenvectors)
            lhs = mat @ v
            rhs = v * w[..., None, :]
            tol = 1e-4 if mat.dtype == numpy.float32 else 1e-10
            numpy.testing.assert_allclose(lhs, rhs, rtol=tol, atol=tol)

            # Verify eigvals matches sorted eigenvalues
            got_w = numpy.asarray(numers.linalg.eigvals(ours(mat)))
            want_w = numpy.linalg.eigvals(mat)
            assert got_w.dtype == want_w.dtype and got_w.shape == want_w.shape
            for idx in numpy.ndindex(got_w.shape[:-1]):
                gs = sorted(got_w[idx], key=lambda z: (round(float(z.real), 6), float(z.imag)))
                ws = sorted(want_w[idx], key=lambda z: (round(float(z.real), 6), float(z.imag)))
                numpy.testing.assert_allclose(gs, ws, rtol=tol, atol=tol)


def test_linalg_cond_and_norms():
    m = numpy.array([[2.0, 1.0], [1.0, 3.0]])
    batch = numpy.stack([m, m * 2.0])
    for arr in [m, m.astype(numpy.float32), m.astype(numpy.int32), batch]:
        for p in [None, 1, -1, 2, -2, numpy.inf, -numpy.inf, "fro"]:
            assert numers.linalg.cond._in_rust(ours(arr), p=p)
            check_call(numpy.linalg.cond, numers.linalg.cond, [arr], {"p": p})

    check_call(numpy.linalg.cond, numers.linalg.cond, [numpy.zeros((2, 2))])
    check_call(numpy.linalg.cond, numers.linalg.cond, [numpy.array([[1.0, 2.0, 3.0], [4.0, 5.0, 7.0]])])

    for ord_ in ["fro", "nuc", 1, -1, 2, -2, numpy.inf, -numpy.inf]:
        for kd in [False, True]:
            assert numers.linalg.matrix_norm._in_rust(ours(m), keepdims=kd, ord=ord_)
            check_call(numpy.linalg.matrix_norm, numers.linalg.matrix_norm, [m], {"keepdims": kd, "ord": ord_})
            check_call(numpy.linalg.matrix_norm, numers.linalg.matrix_norm, [batch.astype(numpy.float32)], {"keepdims": kd, "ord": ord_})

    v = numpy.array([[3.0, -4.0, 1.0], [1.0, 2.0, 2.0]])
    for ord_ in [2, 1, -1, 0, numpy.inf, -numpy.inf, 3, -3]:
        for ax in [None, 0, 1, (0, 1)]:
            for kd in [False, True]:
                assert numers.linalg.vector_norm._in_rust(ours(v), axis=ax, keepdims=kd, ord=ord_)
                check_call(numpy.linalg.vector_norm, numers.linalg.vector_norm, [v], {"axis": ax, "keepdims": kd, "ord": ord_})
    check_call(numpy.linalg.vector_norm, numers.linalg.vector_norm, [v.astype(numpy.float32)], {"axis": 1, "ord": 2})


def test_linalg_remaining_array_api_functions():
    a = numpy.array([[1.0, 2.0], [3.0, 4.0]])
    b = numpy.array([[5.0, 6.0], [7.0, 8.0]])
    c3 = numpy.arange(12.0).reshape(2, 2, 3)
    d3 = numpy.arange(12.0, 24.0).reshape(2, 2, 3)

    # linalg.cross
    assert numers.linalg.cross._in_rust(ours(c3), ours(d3), axis=-1)
    check_call(numpy.linalg.cross, numers.linalg.cross, [c3, d3], {"axis": -1})
    check_call(numpy.linalg.cross, numers.linalg.cross, [c3.transpose(2, 0, 1), d3.transpose(2, 0, 1)], {"axis": 0})

    # linalg.diagonal & linalg.trace (axis1=-2, axis2=-1!)
    m3 = numpy.arange(24).reshape(2, 3, 4)
    assert numers.linalg.diagonal._in_rust(ours(m3), offset=1)
    got_d, _ = check_call(numpy.linalg.diagonal, numers.linalg.diagonal, [m3], {"offset": 1})
    assert not got_d.flags.writeable
    check_call(numpy.linalg.diagonal, numers.linalg.diagonal, [m3], {"offset": -1})

    assert numers.linalg.trace._in_rust(ours(m3), offset=1)
    check_call(numpy.linalg.trace, numers.linalg.trace, [m3], {"offset": 1})
    check_call(numpy.linalg.trace, numers.linalg.trace, [m3[0].astype(numpy.bool_)])
    check_call(numpy.linalg.trace, numers.linalg.trace, [m3], {"dtype": numpy.float32})

    # linalg.matmul, linalg.matrix_transpose, linalg.outer, linalg.tensordot, linalg.vecdot
    assert numers.linalg.matmul._in_rust(ours(a), ours(b))
    check_call(numpy.linalg.matmul, numers.linalg.matmul, [a, b])
    check_call(numpy.linalg.matmul, numers.linalg.matmul, [a[0], b[0]])

    assert numers.linalg.matrix_transpose._in_rust(ours(m3))
    check_call(numpy.linalg.matrix_transpose, numers.linalg.matrix_transpose, [m3])

    assert numers.linalg.outer._in_rust(ours(a[0]), ours(b[0]))
    check_call(numpy.linalg.outer, numers.linalg.outer, [a[0], b[0]])

    assert numers.linalg.tensordot._in_rust(ours(a), ours(b), axes=1)
    check_call(numpy.linalg.tensordot, numers.linalg.tensordot, [a, b], {"axes": 1})

    assert numers.linalg.vecdot._in_rust(ours(a), ours(b), axis=0)
    check_call(numpy.linalg.vecdot, numers.linalg.vecdot, [a, b], {"axis": 0})

    # linalg.matrix_power
    for n in [0, 1, 2, 5, -1, -2]:
        assert numers.linalg.matrix_power._in_rust(ours(a), n)
        check_call(numpy.linalg.matrix_power, numers.linalg.matrix_power, [a, n])
    check_call(numpy.linalg.matrix_power, numers.linalg.matrix_power, [numpy.stack([a, b]), -1])
    check_call(numpy.linalg.matrix_power, numers.linalg.matrix_power, [a.astype(numpy.int32), 3])
    check_call(numpy.linalg.matrix_power, numers.linalg.matrix_power, [a.astype(numpy.int32), -1])

    # linalg.multi_dot
    v1 = numpy.array([1.0, 2.0])
    m23 = numpy.arange(6.0).reshape(2, 3)
    m32 = numpy.arange(6.0).reshape(3, 2)
    v2 = numpy.array([3.0, 4.0])
    assert numers.linalg.multi_dot._in_rust([ours(v1), ours(m23), ours(m32), ours(v2)])
    check_call(numpy.linalg.multi_dot, numers.linalg.multi_dot, [[v1, m23, m32, v2]])
    check_call(numpy.linalg.multi_dot, numers.linalg.multi_dot, [[a, b, a]])
    out_md = numpy.empty((2, 2))
    out_md_nr = ours(out_md.copy())
    assert numers.linalg.multi_dot._in_rust([ours(a), ours(b)], out=out_md_nr)
    numpy.linalg.multi_dot([a, b], out=out_md)
    numers.linalg.multi_dot([ours(a), ours(b)], out=out_md_nr)
    numpy.testing.assert_allclose(numpy.asarray(out_md_nr), out_md)

    # linalg.tensorinv & linalg.tensorsolve
    eye4 = numpy.eye(4).reshape(2, 2, 2, 2)
    a4 = eye4 + 0.1 * numpy.arange(16.0).reshape(2, 2, 2, 2)
    assert numers.linalg.tensorinv._in_rust(ours(a4), 2)
    check_call(numpy.linalg.tensorinv, numers.linalg.tensorinv, [a4], {"ind": 2})
    a6 = numpy.eye(6).reshape(2, 3, 2, 3)
    assert numers.linalg.tensorinv._in_rust(ours(a6.astype(numpy.float32)), 2)
    check_call(numpy.linalg.tensorinv, numers.linalg.tensorinv, [a6.astype(numpy.float32)], {"ind": 2})

    rhs = numpy.arange(6.0).reshape(2, 3)
    assert numers.linalg.tensorsolve._in_rust(ours(a6), ours(rhs))
    check_call(numpy.linalg.tensorsolve, numers.linalg.tensorsolve, [a6, rhs])
    a6_perm = numpy.transpose(a6, (0, 2, 1, 3))
    assert numers.linalg.tensorsolve._in_rust(ours(a6_perm), ours(rhs), axes=(1, 3))
    check_call(numpy.linalg.tensorsolve, numers.linalg.tensorsolve, [a6_perm, rhs], {"axes": (1, 3)})


def test_fallbacks_to_numpy():
    a = numpy.array([[1.0, 2.0], [3.0, 4.0]])
    c = a + 1j
    assert not numers.kron._in_rust(ours(c), ours(a))
    assert not numers.tensordot._in_rust(ours(a), ours(a), axes=-1)
    assert not numers.einsum._in_rust("ij->ij", ours(a), optimize=["einsum_path", (0,)])
    assert not numers.einsum_path._in_rust("ij->ij", ours(a), einsum_call=True)
    assert not numers.linalg.eig._in_rust(ours(numpy.array([[numpy.nan, 0.0], [0.0, 1.0]])))
    assert not numers.linalg.eigvals._in_rust(ours(numpy.ones((2, 3))))
    assert not numers.linalg.cond._in_rust(ours(numpy.zeros((0, 0))))
    assert not numers.linalg.matrix_norm._in_rust(ours(a), ord="invalid")
    assert not numers.linalg.vector_norm._in_rust(ours(numpy.array([0.0, 1.0])), ord=-1)
    assert not numers.linalg.vector_norm._in_rust(ours(a), axis=[0, 1])
    assert not numers.linalg.diagonal._in_rust(ours(numpy.array([1, 2])))
    assert not numers.linalg.trace._in_rust(ours(numpy.array([1, 2])))
    assert not numers.linalg.outer._in_rust(ours(a), ours(a[0]))
    assert not numers.linalg.matmul._in_rust(ours(a), b=ours(a))
    assert not numers.linalg.matrix_transpose._in_rust(x=ours(a))
    assert not numers.linalg.matrix_power._in_rust(ours(numpy.zeros((2, 2))), -1)
    assert not numers.linalg.tensorinv._in_rust(ours(a), ind=0)
    assert not numers.linalg.tensorsolve._in_rust(ours(numpy.zeros((2, 2, 2, 2))), ours(a))
    assert not numers.linalg.multi_dot._in_rust([ours(a)])
    assert not _ran_in_rust("vecdot", ours(c[0]), ours(a[0]))
    assert not _ran_in_rust("matvec", ours(c), ours(a[0]))
    assert not _ran_in_rust("vecmat", ours(a[0]), ours(c))

    # Verify fallback calls still match NumPy errors/values
    check_call(numpy.linalg.outer, numers.linalg.outer, [a, a[0]])
    check_call(numpy.linalg.cond, numers.linalg.cond, [numpy.zeros((0, 0))])
    check_call(numpy.linalg.vector_norm, numers.linalg.vector_norm, [numpy.array([0.0, 1.0])], {"ord": -1})
    check_call(numpy.linalg.vector_norm, numers.linalg.vector_norm, [a], {"axis": [0, 1]})
    check_call(numpy.linalg.matrix_power, numers.linalg.matrix_power, [numpy.zeros((2, 2)), -1])
    check_call(numpy.linalg.tensorinv, numers.linalg.tensorinv, [a], {"ind": 0})
    check_call(numpy.linalg.diagonal, numers.linalg.diagonal, [numpy.array([1, 2])])
    check_call(numpy.linalg.trace, numers.linalg.trace, [numpy.array([1, 2])])
    check_call(numpy.einsum, numers.einsum, ["ij,jk->ik", c, a])


def test_refcounts_and_order():
    import sys

    a = ours(numpy.array([[2.0, 1.0], [1.0, 3.0]]))
    b = ours(numpy.array([[1.0, 2.0], [3.0, 4.0]]))
    v = ours(numpy.array([1.0, 2.0]))
    t4 = ours(numpy.eye(4).reshape(2, 2, 2, 2))
    before = [sys.getrefcount(x) for x in (a, b, v, t4)]
    for _ in range(50):
        numers.kron(a, b)
        numers.tensordot(a, b, axes=1)
        numers.vecdot(v, v)
        numers.matvec(a, v)
        numers.vecmat(v, a)
        numers.einsum("ij,jk->ik", a, b, order="F")
        numers.einsum_path("ij,jk->ik", a, b)
        numers.linalg.cond(a)
        numers.linalg.diagonal(a)
        numers.linalg.eig(a)
        numers.linalg.eigvals(a)
        numers.linalg.matmul(a, b)
        numers.linalg.matrix_norm(a)
        numers.linalg.matrix_power(a, 2)
        numers.linalg.matrix_power(a, -1)
        numers.linalg.matrix_transpose(a)
        numers.linalg.multi_dot([a, b])
        numers.linalg.outer(v, v)
        numers.linalg.tensordot(a, b, axes=1)
        numers.linalg.tensorinv(t4, 2)
        numers.linalg.tensorsolve(t4, a)
        numers.linalg.trace(a)
        numers.linalg.vecdot(v, v)
        numers.linalg.vector_norm(v)
    assert [sys.getrefcount(x) for x in (a, b, v, t4)] == before

    f_res = numers.einsum("ij,jk->ik", a, b, order="F")
    assert f_res.flags.f_contiguous
    numpy.testing.assert_allclose(numpy.asarray(f_res), numpy.asarray(a) @ numpy.asarray(b))



def test_large_work_without_the_gil():
    # Large enough for `watched` to let the GIL go; the result used to be made without it.
    a = numpy.arange(160 * 160 * 120).reshape(1, 1, 1, 160, 160, 120)
    b = numpy.arange(160 * 160 * 120 * 3).reshape(160, 160, 120, 3)
    want = numpy.einsum("...lmn,lmno->...o", a, b)
    numpy.testing.assert_array_equal(numers.einsum("...lmn,lmno->...o", numers.asarray(a), b), want)
