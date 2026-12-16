"""numers.native.Array: numers' own array, seen by NumPy without copies."""

import copy
import pickle

import numpy
import pytest

import numers
import numers.native as nn


def test_type_and_dtype():
    a = nn.arange(12.0).reshape(3, 4)
    assert type(a) is nn.Array and not isinstance(a, numpy.ndarray)
    assert nn.ndarray is nn.Array
    assert a.dtype == numpy.float64 and a.dtype == "f8" and a.dtype == nn.dtype("float64")
    assert a.dtype != "f4" and hash(a.dtype) == hash(numpy.dtype("float64"))
    assert (a.shape, a.ndim, a.size, a.itemsize, a.nbytes, a.strides) == ((3, 4), 2, 12, 8, 96, (32, 8))
    assert repr(nn.dtype("int32")) == "dtype('int32')" and nn.dtype("int32").type is numpy.int32
    assert pickle.loads(pickle.dumps(nn.dtype("u2"))) == "uint16"
    with pytest.raises(TypeError):
        nn.dtype("U3")


def test_numpy_sees_the_same_memory():
    a = nn.zeros((2, 3))
    v = a.to_numpy()
    assert type(v) is numpy.ndarray and numpy.shares_memory(v, numpy.asarray(a))
    v[1, 2] = 5.0
    assert a[1, 2] == 5.0
    m = memoryview(a)
    assert (m.format, m.shape, m.strides, m.readonly) == ("d", (2, 3), (24, 8), False)
    b = nn.asarray(v)  # back without a copy
    b[0, 0] = 7.0
    assert v[0, 0] == 7.0 and a[0, 0] == 7.0


def test_views_and_writes():
    a = nn.arange(12.0).reshape(3, 4)
    b = a[:, 1::2]
    assert type(b) is nn.Array and b.shape == (3, 2) and not b.c_contiguous
    b[0, 0] = 100.0
    assert a[0, 1] == 100.0
    del a
    assert b.sum() == 100.0 + 3 + 5 + 7 + 9 + 11  # the view keeps the memory alive
    t = nn.ones((2, 3)).T
    assert t.f_contiguous and t.shape == (3, 2)


def test_results_are_ours():
    a = nn.arange(6.0)
    for r in (a + 1, -a, a[a > 2], numpy.sin(a), numpy.mean(a.reshape(2, 3), axis=0), nn.linalg.inv(nn.eye(3)),
              nn.random.default_rng(1).normal(size=3), nn.fft.fft(a), nn.add.accumulate(a), a.copy()):
        assert type(r) is nn.Array, type(r)
    assert type(a.sum()) is numpy.float64
    assert type(nn.linalg.svd(nn.eye(2)).S) is nn.Array
    assert type(nn.array(["x"])) is nn.Array and nn.array(["x"]).dtype == "U1"  # NumPy's bytes, our array
    assert repr(nn.arange(3)) == "array([0, 1, 2])"


def test_in_place_and_out():
    a = nn.ones(4)
    same = a
    a += 1
    assert a is same and (a.to_numpy() == 2).all()
    out = nn.empty(4)
    assert nn.add(a, 1, out=out) is out and out[0] == 3
    a.sort()


def test_read_only():
    a = nn.arange(3.0)
    a.writeable = False
    with pytest.raises(ValueError):
        a[0] = 1
    assert memoryview(a).readonly and not numpy.frombuffer(a, dtype="u1").flags.writeable
    with pytest.raises(ValueError):
        a.writeable = True
    assert not a.to_numpy().flags.writeable


def test_copies():
    a = nn.arange(6).reshape(2, 3)
    for c in (copy.copy(a), copy.deepcopy(a), pickle.loads(pickle.dumps(a)), a.copy(), a.copy("F")):
        assert type(c) is nn.Array and (c.to_numpy() == a.to_numpy()).all()
        assert not numpy.shares_memory(c.to_numpy(), a.to_numpy())
    assert a.copy("F").f_contiguous


@pytest.mark.skipif(numers._NATIVE, reason="numers.Array is numers.native.Array in native mode")
def test_old_type_untouched():
    a = numers.arange(3.0)
    assert type(a) is numers.Array and isinstance(a, numpy.ndarray)
    assert pickle.loads(pickle.dumps(a)).tolist() == [0.0, 1.0, 2.0]


def test_libraries():
    pd = pytest.importorskip("pandas")
    a = nn.arange(6.0).reshape(3, 2)
    assert pd.DataFrame(a).shape == (3, 2)


def test_ufuncs_run_in_the_core():
    from numers._numers import _by_core

    a = nn.arange(6.0).reshape(2, 3)
    i = nn.asarray(numpy.arange(6, dtype=numpy.int32))
    assert _by_core("add", a, 1) and _by_core("sqrt", a) and _by_core("less", i, 2.5)
    assert _by_core("add", numpy.arange(3.0), 1)  # NumPy's array in, numers' out
    out = nn.zeros((2, 3))
    assert _by_core("add", a, a, out=out) and out[1, 2] == 10.0
    assert not _by_core("floor_divide", i, 0)  # NumPy warns about the zero
    assert not _by_core("add", numpy.ma.array([1.0, 2.0], mask=[0, 1]), 1.0)  # subclasses stay NumPy's
    assert not _by_core("add", numpy.matrix([[1.0]]), 1.0)


def test_ops_reduce_select_run_in_the_core():
    from numers._numers import _by_core, _ops_by_core, _reduce_by_core

    a = nn.arange(6.0).reshape(2, 3)
    i = nn.asarray(numpy.arange(1, 7, dtype=numpy.int32).reshape(2, 3))
    cond = a > 2.0
    m = nn.arange(4.0).reshape(2, 2)
    out = nn.zeros((2, 3))
    out_i = nn.zeros((2, 3), dtype="int32")

    # Remaining ufuncs + select + matmul
    assert _by_core("ldexp", a, i)
    assert _by_core("ldexp", a, 2, out=out) and out[0, 1] == 4.0
    assert _by_core("divmod", i, 2)
    assert _by_core("divmod", i, 2, out=(out_i, nn.zeros((2, 3), dtype="int32")))
    assert _by_core("frexp", a)
    assert _by_core("modf", a)
    assert _by_core("where", cond, a, -1.0)
    assert _by_core("clip", a, 1.0, 4.0)
    assert _by_core("clip", a, 1.0, 4.0, out=out) and out[1, 2] == 4.0
    assert _by_core("matmul", m, m)
    assert not _by_core("divmod", i, 0)

    # Reductions (methods, norm, ufunc.reduce, dtype/out/initial)
    assert _reduce_by_core("sum", a) and _reduce_by_core("mean", a, axis=0)
    assert _reduce_by_core("argmax", a, axis=1)
    assert _reduce_by_core("sum", a, dtype="float32", initial=1.0)
    red_out = nn.zeros((3,))
    assert _reduce_by_core("sum", a, axis=0, out=red_out) and red_out[0] == 3.0
    assert _reduce_by_core("add.reduce", a) and _reduce_by_core("multiply.reduce", i)
    assert _reduce_by_core("bitwise_and.reduce", i) and _reduce_by_core("bitwise_or.reduce", i)
    assert _reduce_by_core("bitwise_xor.reduce", i) and _reduce_by_core("logical_xor.reduce", cond)
    assert _reduce_by_core("norm", a)

    # Operators (require native mode)
    if numers._NATIVE:
        b = nn.arange(6.0).reshape(2, 3)
        assert _ops_by_core("+", b, 1) and _ops_by_core("+=", b, 1)
        assert _ops_by_core("//=", i.copy(), 2)
        assert _ops_by_core("**", b, 2) and _ops_by_core("**=", b, 2)
        assert _ops_by_core("divmod", i, 2)
        assert _ops_by_core("@", m, m) and _ops_by_core("@=", m.copy(), m)
        assert _ops_by_core("neg", b) and _ops_by_core("<", b, 3.0)
        # Verify in-place preserves object identity
        same = b
        b += 1.0
        assert b is same
        m2 = m.copy()
        same_m = m2
        m2 @= m
        assert m2 is same_m
        # Verify no NumPy view was materialized during core calls
        fresh = nn.ones((2, 2)) + 0.0
        assert not fresh._has_view
        _ = fresh + 1.0
        fresh += 2.0
        _ = fresh @ fresh
        _ = fresh.sum()
        _ = numers.where(fresh > 0.0, fresh, 0.0)
        _ = numpy._core.umath.clip(fresh, 0.0, 2.0)
        _ = numers.add.reduce(fresh)
        _ = numers.divmod(fresh, 2.0)
        assert not fresh._has_view


def test_phase4_native_methods_avoid_numpy_view():
    base_np = numpy.arange(6.0).reshape(2, 3)
    a = nn.arange(6.0).reshape(2, 3)
    assert not a._has_view

    # clip as method (plus function & ufunc dispatch in native mode)
    c1 = a.clip(1.0, 4.0)
    assert type(c1) is nn.Array and not c1._has_view and not a._has_view
    assert c1.tolist() == base_np.clip(1.0, 4.0).tolist()
    if numers._NATIVE:
        assert numers.clip._in_rust(a, 1.0, 4.0)
        c2 = numpy.clip(a, 1.0, 4.0)
        c3 = numers.clip(a, 1.0, 4.0)
        assert type(c2) is nn.Array and not c2._has_view
        assert type(c3) is nn.Array and not c3._has_view
        assert c2.tolist() == c3.tolist() == base_np.clip(1.0, 4.0).tolist()

    # repr, str, printoptions, tolist, item, tobytes, real/imag/mT
    assert repr(a) == repr(base_np)
    assert str(a) == str(base_np)
    f = nn.arange(2.0) + 1.23456
    f_np = numpy.arange(2.0) + 1.23456
    assert not f._has_view
    with numpy.printoptions(precision=2):
        assert repr(f) == repr(f_np)
        assert str(f) == str(f_np)
    assert not f._has_view

    assert a.tolist() == base_np.tolist()
    assert a.item(0, 1) == 1.0 and isinstance(a.item(0, 1), float)
    assert a.item(-1) == 5.0 and a.item((1, -2)) == 4.0
    assert nn.array(7).item() == 7 and nn.array(7).tolist() == 7
    assert a.tobytes() == base_np.tobytes()
    assert a.tobytes("F") == base_np.tobytes("F")
    assert a[:, ::2].tobytes("K") == base_np[:, ::2].tobytes("K")

    assert a.real is a
    assert a.imag.tolist() == base_np.imag.tolist() and not a.imag.writeable
    assert a.mT.tolist() == base_np.mT.tolist() and a.mT._same_storage(a)
    assert not a._has_view

    # complex .real / .imag zero-copy views + setters (slice gives a fresh NativeArray view)
    z = nn.array([0.0 + 0.0j, 1.0 + 0.0j])[::1]
    assert not z._has_view
    zr, zi = z.real, z.imag
    assert type(zr) is nn.Array and zr._same_storage(z) and not zr._has_view
    assert type(zi) is nn.Array and zi._same_storage(z) and not zi._has_view
    z.real = 10.0
    z.imag = nn.arange(2.0) - 2.0
    assert z.tolist() == [10.0 - 2.0j, 10.0 - 1.0j]
    assert not z._has_view

    # basic __setitem__ without NumPy view
    w = nn.zeros((2, 3)) + 0.0
    assert not w._has_view
    w[0, 1] = 9.0
    w[1, :] = nn.arange(10.0, 13.0)
    assert not w._has_view
    assert w.tolist() == [[0.0, 9.0, 0.0], [10.0, 11.0, 12.0]]
