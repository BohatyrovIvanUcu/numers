"""Targeted tests for Wave 1c array creation and window functions against NumPy."""

import warnings

import numpy
import pytest

import numers

NATIVE = not issubclass(numers.Array, numpy.ndarray)  # numers' own array holds 0-d arrays too


def ours(a):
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


def check_one(got, want, ulp=0, check_values=True, check_flags=True):
    if isinstance(want, tuple):
        assert isinstance(got, tuple) and len(got) == len(want)
        if len(want) == 2 and isinstance(want[0], type) and issubclass(want[0], Exception):
            assert got[0] is want[0]
            return
        for g, w in zip(got, want, strict=True):
            check_one(g, w, ulp=ulp, check_values=check_values, check_flags=check_flags)
        return
    if not isinstance(want, numpy.ndarray):
        assert type(got) is type(want), f"{type(got)} != {type(want)}"
        numpy.testing.assert_equal(got, want)
        return
    assert type(got) is (numers.Array if want.ndim or NATIVE else numpy.ndarray)
    assert (got.dtype, got.dtype.char, got.shape) == (want.dtype, want.dtype.char, want.shape)
    if check_flags:
        assert str(got.flags) == str(want.flags)
        assert [s for s, n in zip(got.strides, got.shape) if n > 1] == [
            s for s, n in zip(want.strides, want.shape) if n > 1
        ]
    if not check_values:
        return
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


def check_call(name, args, kwargs=None, ulp=0, check_values=True, check_flags=True, map_args=True):
    kwargs = kwargs or {}
    np_fn = getattr(numpy, name)
    nr_fn = getattr(numers, name)
    want, want_log = outcome(np_fn, args, kwargs)
    nr_args = [ours(a) for a in args] if map_args else args
    got, got_log = outcome(nr_fn, nr_args, kwargs)
    assert got_log == want_log, f"{name}: {got_log} != {want_log}"
    check_one(got, want, ulp=ulp, check_values=check_values, check_flags=check_flags)


def test_zeros_ones_empty_full_and_like():
    for shape in (5, (2, 3), (0, 4), (2, 0, 3)):
        for dt in (None, bool, int, "i4", "u1", "f4", "f8"):
            for order in ("C", "F"):
                kw = {"order": order}
                if dt is not None:
                    kw["dtype"] = dt
                assert numers.zeros._in_rust(shape, **kw)
                assert numers.ones._in_rust(shape, **kw)
                assert numers.empty._in_rust(shape, **kw)
                check_call("zeros", [shape], kw)
                check_call("ones", [shape], kw)
                check_call("empty", [shape], kw, check_values=False)

                fv = True if dt is bool else 7 if dt in (int, "i4", "u1") else 3.5
                assert numers.full._in_rust(shape, fv, **kw)
                check_call("full", [shape, fv], kw)

    # 0-d falls back to plain ndarray
    assert not numers.zeros._in_rust(())
    check_call("zeros", [()])
    check_call("full", [(), 5])

    # *_like variants
    for base in (
        numpy.arange(6.0).reshape(2, 3),
        numpy.asfortranarray(numpy.arange(6, dtype=numpy.int32).reshape(2, 3)),
    ):
        for fn in ("zeros_like", "ones_like", "empty_like"):
            assert getattr(numers, fn)._in_rust(ours(base))
            check_call(fn, [base], check_values=(fn != "empty_like"))
            check_call(fn, [base], {"dtype": numpy.float32, "shape": (3, 2)}, check_values=(fn != "empty_like"))
        assert numers.full_like._in_rust(ours(base), 9)
        check_call("full_like", [base, 9])
        check_call("full_like", [base, 2.5], {"dtype": numpy.float32, "order": "C"})

    # subok=False falls back cleanly to NumPy
    a = numpy.ones((2, 2))
    assert not numers.zeros_like._in_rust(ours(a), subok=False)
    res = numers.zeros_like(ours(a), subok=False)
    numpy.testing.assert_array_equal(res, numpy.zeros_like(a))


def test_arange_linspace_logspace_geomspace():
    for args, kw in [
        ([10], {}),
        ([2, 10], {}),
        ([10, 2, -2], {}),
        ([5, 1, 1], {}),
        ([0.0, 1.0, 0.25], {}),
        ([0, 5], {"dtype": numpy.float32}),
    ]:
        assert numers.arange._in_rust(*args, **kw)
        check_call("arange", args, kw)

    # Zero step falls back to ZeroDivisionError
    assert not numers.arange._in_rust(0, 5, 0)
    check_call("arange", [0, 5, 0])

    for kw in (
        {},
        {"num": 5, "endpoint": False},
        {"num": 1, "retstep": True},
        {"num": 5, "retstep": True},
        {"num": 5, "dtype": int},
        {"num": 0, "retstep": True},
    ):
        assert numers.linspace._in_rust(-1.9, 1.9, **kw)
        check_call("linspace", [-1.9, 1.9], kw, ulp=2, check_flags=False)

    assert numers.logspace._in_rust(1.0, 3.0, 4)
    check_call("logspace", [1.0, 3.0, 4], ulp=2, check_flags=False)
    check_call("logspace", [1.0, 3.0, 3], {"endpoint": False, "base": 2.0, "dtype": numpy.float32}, ulp=2, check_flags=False)

    assert numers.geomspace._in_rust(1.0, 1000.0, 4)
    check_call("geomspace", [1.0, 1000.0, 4], ulp=2, check_flags=False)
    check_call("geomspace", [-1.0, -1000.0, 4], ulp=2, check_flags=False)
    assert not numers.geomspace._in_rust(0.0, 10.0, 4)
    check_call("geomspace", [0.0, 10.0, 4])


def test_eye_identity_tri_tril_triu_diag_diagflat_vander():
    assert numers.eye._in_rust(3, 4, k=1)
    check_call("eye", [3, 4], {"k": 1})
    check_call("eye", [4], {"k": -1, "dtype": int, "order": "F"})
    assert numers.identity._in_rust(4)
    check_call("identity", [4])
    check_call("identity", [3], {"dtype": numpy.int16})

    assert numers.tri._in_rust(3, 4, k=-1)
    check_call("tri", [3, 4], {"k": -1})
    check_call("tri", [3], {"k": 1, "dtype": bool})

    m = numpy.arange(12.0).reshape(3, 4)
    for k in (-2, 0, 1):
        assert numers.tril._in_rust(ours(m), k=k)
        assert numers.triu._in_rust(ours(m), k=k)
        check_call("tril", [m], {"k": k})
        check_call("triu", [m], {"k": k})
    # 1D tril/triu broadcasts to 2D
    v1 = numpy.arange(1, 5)
    check_call("tril", [v1])
    check_call("triu", [v1], {"k": 1})

    for k in (-1, 0, 2):
        assert numers.diag._in_rust(ours(v1), k=k)
        assert numers.diag._in_rust(ours(m), k=k)
        assert numers.diagflat._in_rust(ours(m), k=k)
        check_call("diag", [v1], {"k": k})
        check_call("diag", [m], {"k": k}, check_flags=False)
        check_call("diagflat", [m], {"k": k})

    vx = numpy.array([1, 2, 3, 4], dtype=numpy.int32)
    for kw in ({}, {"N": 3, "increasing": True}, {"N": 0}):
        assert numers.vander._in_rust(ours(vx), **kw)
        check_call("vander", [vx], kw)
    vf = numpy.array([1.0, 2.5, -3.0], dtype=numpy.float32)
    check_call("vander", [vf], {"N": 4})


def test_meshgrid_indices_and_windows():
    x = numpy.array([1.0, 2.0, 3.0])
    y = numpy.array([10.0, 20.0])
    for idx in ("xy", "ij"):
        assert numers.meshgrid._in_rust(ours(x), ours(y), indexing=idx)
        check_call("meshgrid", [x, y], {"indexing": idx})
    check_call("meshgrid", [x])
    check_call("meshgrid", [])
    assert not numers.meshgrid._in_rust(ours(x), ours(y), sparse=True)
    check_call("meshgrid", [x, y], {"sparse": True}, check_flags=False)

    assert numers.indices._in_rust((2, 3))
    check_call("indices", [(2, 3)])
    check_call("indices", [(2, 3)], {"dtype": numpy.float32, "sparse": True}, check_flags=False)

    assert numers.tril_indices._in_rust(3, k=1, m=4)
    assert numers.triu_indices._in_rust(3, k=-1, m=4)
    check_call("tril_indices", [3], {"k": 1, "m": 4})
    check_call("triu_indices", [3], {"k": -1, "m": 4})

    m2 = numpy.zeros((3, 4))
    assert numers.tril_indices_from._in_rust(ours(m2), k=1)
    assert numers.triu_indices_from._in_rust(ours(m2), k=-1)
    check_call("tril_indices_from", [m2], {"k": 1})
    check_call("triu_indices_from", [m2], {"k": -1})

    assert numers.diag_indices._in_rust(4, ndim=3)
    check_call("diag_indices", [4], {"ndim": 3})
    sq = numpy.zeros((3, 3, 3))
    assert numers.diag_indices_from._in_rust(ours(sq))
    check_call("diag_indices_from", [sq])

    assert numers.mask_indices._in_rust(4, numpy.triu, 1)
    check_call("mask_indices", [4, numpy.triu, 1], check_flags=False)

    for wname in ("bartlett", "blackman", "hamming", "hanning"):
        for mlen in (-1, 0, 1, 5, 12):
            assert getattr(numers, wname)._in_rust(mlen)
            check_call(wname, [mlen], ulp=2)
    for mlen in (-1, 0, 1, 5, 12):
        assert numers.kaiser._in_rust(mlen, 4.5)
        check_call("kaiser", [mlen, 4.5], ulp=4)


def test_creation_keeps_dtype_and_raises_like_numpy():
    # Byte order and fields of the dtype are kept: NumPy makes those arrays.
    for make in (lambda d: numers.arange(3, dtype=d), lambda d: numers.zeros(3, d),
                 lambda d: numers.array([1, 2, 3], dtype=d), lambda d: numers.arange(3.0).astype(d)):
        assert make(">i4").dtype == numpy.dtype(">i4")
        assert make(">f8").dtype == numpy.dtype(">f8")
    assert numers.zeros(2, ("i4", [("a", "<i2"), ("b", "<i2")])).dtype.names == ("a", "b")
    a = numers.arange(4, dtype="i2")
    assert numers.array(a, dtype=numpy.dtype("i2").newbyteorder(), copy=None) is not a
    b = numers.arange(4, dtype="l")
    same = "q" if numpy.dtype("l").itemsize == 8 else "i"  # another name for C long's type
    assert numers.array(b, dtype=same, copy=None).base is b

    # Lists are read into the dtype asked for, without a detour through float64 or wrapping.
    big = [9923372036854775807, 104783749223640]
    assert numers.array(big, dtype=numpy.uint64).tolist() == big
    for value in (128, -129):
        with pytest.raises(OverflowError):
            numers.array([value], dtype=numpy.int8)
    with pytest.raises(OverflowError):
        numers.array(300, dtype=numpy.int8, ndmin=1)
    with pytest.raises(OverflowError):
        numers.array([numpy.uint64(2**64 - 1)], dtype=numpy.int64)

    # Errors from reading a list stand, instead of being read again by NumPy. Here the item
    # changes the list while it is read, which NumPy reports once.
    obj = []

    class Bad:
        def __len__(self):
            obj[0][0] = 2
            raise ValueError("not a sequence")

        def __getitem__(self, i):
            pass

    obj.append([numpy.array(2), Bad()])
    with pytest.raises(RuntimeError):
        numers.array(obj)

    # A like function with a shape of another length is in C order, as in NumPy.
    f = numpy.arange(6).reshape((2, 3), order="F")
    for like in ("zeros_like", "ones_like", "empty_like"):
        assert getattr(numers, like)(f, shape=(5, 6, 7)).flags.c_contiguous
        assert getattr(numers, like)(f, shape=(5, 6)).flags.f_contiguous
    assert numers.full_like(f, 1, shape=(5, 6, 7)).flags.c_contiguous
