"""Targeted tests for Wave 1d-b manipulation, indexing, casting, and bit-packing ops."""

import warnings

import numpy
import pytest

import numers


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


def check_one(got, want, check_flags=False):
    if isinstance(want, (tuple, list)):
        assert type(got) is type(want) and len(got) == len(want)
        if isinstance(want, tuple) and len(want) == 2 and isinstance(want[0], type) and issubclass(want[0], Exception):
            assert got[0] is want[0]
            return
        for g, w in zip(got, want, strict=True):
            check_one(g, w, check_flags=check_flags)
        return
    if want is None:
        assert got is None
        return
    if not isinstance(want, numpy.ndarray):
        assert type(got) is type(want), f"{type(got)} != {type(want)}"
        assert got == want
        return
    assert type(got) is (numers.Array if want.ndim or numers._NATIVE else numpy.ndarray)  # native 0-d: numers' own
    assert (got.dtype, got.dtype.char, got.shape) == (want.dtype, want.dtype.char, want.shape)
    if check_flags:
        for flag in ("c_contiguous", "f_contiguous", "writeable", "aligned"):
            assert getattr(got.flags, flag) == getattr(want.flags, flag)
    numpy.testing.assert_array_equal(numpy.asarray(got), want, strict=True)


def check_call(np_fn, nr_fn, args, kwargs=None, check_flags=False):
    kwargs = kwargs or {}
    want, want_log = outcome(np_fn, args, kwargs)
    got, got_log = outcome(nr_fn, [ours(a) for a in args], kwargs)
    assert got_log == want_log, f"{got_log} != {want_log}"
    check_one(got, want, check_flags=check_flags)
    return got, want


def test_pad_append_insert_delete_resize_trim_copy():
    a = numpy.arange(6).reshape(2, 3)
    assert numers.pad._in_rust(ours(a), 1)
    for mode in ("constant", "edge", "reflect", "symmetric", "wrap"):
        check_call(numpy.pad, numers.pad, [a, ((1, 2), (2, 1))], {"mode": mode}, check_flags=True)
    check_call(numpy.pad, numers.pad, [a, 2], {"mode": "constant", "constant_values": (7, 9)}, check_flags=True)

    b = numpy.arange(6, 12).reshape(2, 3)
    assert numers.append._in_rust(ours(a), ours(b))
    check_call(numpy.append, numers.append, [a, b])
    check_call(numpy.append, numers.append, [a, b.astype(numpy.float64)], {"axis": 1})

    v1 = numpy.array([1, 2, 3, 4])
    assert numers.insert._in_rust(ours(v1), 1, 99)
    check_call(numpy.insert, numers.insert, [v1, 1, 99])
    check_call(numpy.insert, numers.insert, [v1, [1, 3], [77, 88]])
    check_call(numpy.insert, numers.insert, [a, 1, [10, 20]], {"axis": 0})

    assert numers.delete._in_rust(ours(v1), [1, 3])
    check_call(numpy.delete, numers.delete, [v1, [1, 3]])
    check_call(numpy.delete, numers.delete, [a, slice(0, 2)], {"axis": 1})

    assert numers.resize._in_rust(ours(a), (3, 4))
    check_call(numpy.resize, numers.resize, [a, (3, 4)])
    check_call(numpy.resize, numers.resize, [numpy.array([], dtype=numpy.int32), (2, 2)])

    z = numpy.array([[0, 0, 0, 0], [0, 2, 3, 0], [0, 0, 0, 0]])
    assert numers.trim_zeros._in_rust(ours(z))
    check_call(numpy.trim_zeros, numers.trim_zeros, [z], check_flags=True)
    for trim in ("f", "b", "fb"):
        check_call(numpy.trim_zeros, numers.trim_zeros, [numpy.array([0, 0, 1, 0, 2, 0]), trim], check_flags=True)

    assert numers.copy._in_rust(ours(a))
    got_cp, _ = check_call(numpy.copy, numers.copy, [a], {"order": "F"}, check_flags=True)
    assert not numpy.shares_memory(got_cp, a)
    check_call(lambda x: x.copy("F"), lambda x: x.copy("F"), [a], check_flags=True)


def test_mutating_copyto_fill_diagonal_place_put():
    dst_np = numpy.zeros((2, 3), dtype=numpy.float64)
    dst_nr = ours(dst_np.copy())
    src = numpy.arange(6, dtype=numpy.int32).reshape(2, 3)
    mask = numpy.array([[True, False, True], [False, True, False]])
    assert numers.copyto._in_rust(dst_nr, ours(src), casting="safe", where=ours(mask))
    numpy.copyto(dst_np, src, casting="safe", where=mask)
    numers.copyto(dst_nr, ours(src), casting="safe", where=ours(mask))
    numpy.testing.assert_array_equal(numpy.asarray(dst_nr), dst_np, strict=True)

    m_np = numpy.zeros((4, 3), dtype=numpy.int32)
    m_nr = ours(m_np.copy())
    assert numers.fill_diagonal._in_rust(m_nr, [5, 6], wrap=True)
    numpy.fill_diagonal(m_np, [5, 6], wrap=True)
    numers.fill_diagonal(m_nr, [5, 6], wrap=True)
    numpy.testing.assert_array_equal(numpy.asarray(m_nr), m_np, strict=True)

    f_np = numpy.empty((2, 3), dtype=numpy.float32)
    f_nr = ours(f_np.copy())
    numpy.ndarray.fill(f_np, 3.5)
    f_nr.fill(3.5)
    numpy.testing.assert_array_equal(numpy.asarray(f_nr), f_np, strict=True)

    p_np = numpy.arange(6)
    p_nr = ours(p_np.copy())
    pmask = numpy.array([False, True, False, True, False, True])
    assert numers.place._in_rust(p_nr, ours(pmask), [10, 20])
    numpy.place(p_np, pmask, [10, 20])
    numers.place(p_nr, ours(pmask), [10, 20])
    numpy.testing.assert_array_equal(numpy.asarray(p_nr), p_np, strict=True)

    pm_np = numpy.arange(6)
    pm_nr = ours(pm_np.copy())
    assert numers.putmask._in_rust(pm_nr, ours(pmask), [10, 20])
    numpy.putmask(pm_np, pmask, [10, 20])
    numers.putmask(pm_nr, ours(pmask), [10, 20])
    numpy.testing.assert_array_equal(numpy.asarray(pm_nr), pm_np, strict=True)

    q_np = numpy.arange(6)
    q_nr = ours(q_np.copy())
    assert numers.put._in_rust(q_nr, [-1, 0, 1], [99, 88])
    numpy.put(q_np, [-1, 0, 1], [99, 88])
    q_nr.put([-1, 0, 1], [99, 88])
    numpy.testing.assert_array_equal(numpy.asarray(q_nr), q_np, strict=True)


def test_diagonal_trace_selection_and_along_axis():
    m = numpy.arange(24).reshape(2, 3, 4)
    assert numers.diagonal._in_rust(ours(m), offset=1, axis1=1, axis2=2)
    check_call(numpy.diagonal, numers.diagonal, [m], {"offset": 1, "axis1": 1, "axis2": 2}, check_flags=True)
    check_call(lambda x: x.diagonal(-1, 0, 2), lambda x: x.diagonal(-1, 0, 2), [m], check_flags=True)

    assert numers.trace._in_rust(ours(m[0]))
    check_call(numpy.trace, numers.trace, [m[0]])
    check_call(lambda x: x.trace(1, 0, 2), lambda x: x.trace(1, 0, 2), [m])

    assert numers.argwhere._in_rust(ours(m))
    check_call(numpy.argwhere, numers.argwhere, [m % 5 == 0])
    check_call(numpy.argwhere, numers.argwhere, [numpy.array(3)])

    cond = m % 4 == 0
    assert numers.extract._in_rust(ours(cond), ours(m))
    check_call(numpy.extract, numers.extract, [cond, m])

    c1d = numpy.array([True, False, True])
    assert numers.compress._in_rust(ours(c1d), ours(m[0]), axis=0)
    check_call(numpy.compress, numers.compress, [c1d, m[0]], {"axis": 0})
    check_call(lambda x: x.compress([False, True, True, False], axis=1), lambda x: x.compress([False, True, True, False], axis=1), [m[0]])

    idx = numpy.array([[0, 1], [2, 1]])
    choices = [numpy.array([[10, 20], [30, 40]]), numpy.array(5), numpy.array([[-1, -2], [-3, -4]])]
    assert numers.choose._in_rust(ours(idx), ours(choices))
    check_call(numpy.choose, numers.choose, [idx, choices])
    check_call(lambda x, c=choices: x.choose(c), lambda x, c=choices: x.choose(c), [idx])

    x = numpy.arange(-2, 4, dtype=numpy.float64)
    assert numers.select._in_rust([ours(x < 0), ours(x > 1)], [ours(x * 10), ours(x + 1)], default=-9.0)
    check_call(numpy.select, numers.select, [[x < 0, x > 1], [x * 10, x + 1]], {"default": -9.0})

    assert numers.piecewise._in_rust(ours(x), [ours(x < 0), ours(x >= 2)], [-1.0, lambda z: z * 2, 0.0])
    check_call(numpy.piecewise, numers.piecewise, [x, [x < 0, x >= 2], [-1.0, lambda z: z * 2, 0.0]])

    arr2 = numpy.arange(6).reshape(2, 3)
    ai = numpy.array([[2, 0], [1, -1]])
    assert numers.take_along_axis._in_rust(ours(arr2), ours(ai), axis=1)
    check_call(numpy.take_along_axis, numers.take_along_axis, [arr2, ai, 1])

    p_np = arr2.copy()
    p_nr = ours(arr2.copy())
    vals = numpy.array([[100, 200], [300, 400]])
    assert numers.put_along_axis._in_rust(p_nr, ours(ai), ours(vals), 1)
    numpy.put_along_axis(p_np, ai, vals, 1)
    numers.put_along_axis(p_nr, ours(ai), ours(vals), 1)
    numpy.testing.assert_array_equal(numpy.asarray(p_nr), p_np, strict=True)


def test_indices_packbits_and_conversions():
    coords = ([3, 6, 2], [4, 1, -1])
    assert numers.ravel_multi_index._in_rust(coords, (7, 6), mode="clip")
    check_call(numpy.ravel_multi_index, numers.ravel_multi_index, [coords, (7, 6)], {"mode": "clip"})
    assert numers.unravel_index._in_rust([22, 37, 12], (7, 6))
    check_call(numpy.unravel_index, numers.unravel_index, [[22, 37, 12], (7, 6)])
    assert numers.ix_._in_rust([0, 2], [True, False, True])
    check_call(numpy.ix_, numers.ix_, [[0, 2], [True, False, True]])

    bits = numpy.array([[1, 0, 1, 0, 1, 0, 1, 0, 1], [0, 1, 1, 0, 0, 0, 1, 1, 0]], dtype=numpy.uint8)
    assert numers.packbits._in_rust(ours(bits), axis=1, bitorder="little")
    packed = numers.packbits(ours(bits), axis=1, bitorder="little")
    check_call(numpy.packbits, numers.packbits, [bits], {"axis": 1, "bitorder": "little"})
    assert numers.unpackbits._in_rust(packed, axis=1, count=9, bitorder="little")
    check_call(numpy.unpackbits, numers.unpackbits, [numpy.asarray(packed)], {"axis": 1, "count": 9, "bitorder": "little"})

    src = numpy.arange(6, dtype=numpy.int32).reshape(2, 3)
    assert numers.astype._in_rust(ours(src), numpy.float64)
    check_call(numpy.astype, numers.astype, [src, numpy.float64])
    check_call(lambda x: x.astype(numpy.float32, order="F"), lambda x: x.astype(numpy.float32, order="F"), [src], check_flags=True)

    assert numers.ascontiguousarray._in_rust(ours(src.T))
    check_call(numpy.ascontiguousarray, numers.ascontiguousarray, [src.T], check_flags=True)
    assert numers.asfortranarray._in_rust(ours(src))
    check_call(numpy.asfortranarray, numers.asfortranarray, [src], check_flags=True)
    assert numers.asarray_chkfinite._in_rust(ours(src.astype(numpy.float64)))
    check_call(numpy.asarray_chkfinite, numers.asarray_chkfinite, [src.astype(numpy.float64)])
    check_call(numpy.asarray_chkfinite, numers.asarray_chkfinite, [numpy.array([1.0, numpy.nan])])

    assert numers.require._in_rust(ours(src), dtype=numpy.float64, requirements=["F", "O"])
    check_call(numpy.require, numers.require, [src], {"dtype": numpy.float64, "requirements": ["F", "O"]}, check_flags=True)

    assert numers.array._in_rust([[1, 2], [3, 4]], dtype=numpy.float32)
    check_call(numpy.array, numers.array, [[[1, 2], [3, 4]]], {"dtype": numpy.float32})
    assert numers._plain_asarray._in_rust([[1, 2], [3, 4]])
    check_call(numpy.asarray, numers.asarray, [[[1, 2], [3, 4]]])
    assert numers.asanyarray._in_rust(ours(src))
    check_call(numpy.asanyarray, numers.asanyarray, [src])


def test_non_native_byte_order_is_kept():
    # A dtype in the other byte order goes to NumPy, which keeps it.
    swapped = numpy.dtype(numpy.float64).newbyteorder()
    a = ours(numpy.arange(4.0))
    assert not numers.astype._in_rust(a, swapped)
    assert a.astype(swapped).dtype == swapped
    assert numers.empty(4, dtype=swapped).dtype == swapped
    assert numers.concatenate((a, a), dtype=swapped).dtype == swapped
    assert numers.astype._in_rust(a, numpy.dtype("<f8" if numpy.little_endian else ">f8"))
