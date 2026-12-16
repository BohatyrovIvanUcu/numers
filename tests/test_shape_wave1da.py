"""Targeted tests for Wave 1d-a shape manipulation, views, join, split, and queries."""

import warnings

import numpy
import pytest

import numers


def ours(a):
    if isinstance(a, (list, tuple)):
        return type(a)(ours(x) for x in a)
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


def check_one(got, want, check_flags=True):
    if isinstance(want, (tuple, list)):
        assert type(got) is type(want) and len(got) == len(want)
        if isinstance(want, tuple) and len(want) == 2 and isinstance(want[0], type) and issubclass(want[0], Exception):
            assert got[0] is want[0]
            return
        for g, w in zip(got, want, strict=True):
            check_one(g, w, check_flags=check_flags)
        return
    if not isinstance(want, numpy.ndarray):
        assert type(got) is type(want), f"{type(got)} != {type(want)}"
        assert got == want
        return
    assert type(got) is (numers.Array if want.ndim or numers._NATIVE else numpy.ndarray)  # native 0-d: numers' own
    assert (got.dtype, got.dtype.char, got.shape) == (want.dtype, want.dtype.char, want.shape)
    if check_flags:
        assert str(got.flags) == str(want.flags)
        assert [s for s, n in zip(got.strides, got.shape) if n > 1] == [
            s for s, n in zip(want.strides, want.shape) if n > 1
        ]
    numpy.testing.assert_array_equal(numpy.asarray(got), want, strict=True)


def check_call(np_fn, nr_fn, args, kwargs=None, check_flags=True):
    kwargs = kwargs or {}
    want, want_log = outcome(np_fn, args, kwargs)
    got, got_log = outcome(nr_fn, [ours(a) for a in args], kwargs)
    assert got_log == want_log, f"{got_log} != {want_log}"
    check_one(got, want, check_flags=check_flags)
    return got, want


def check_fresh_copy(np_fn, nr_fn, args, kwargs=None):
    """Compare result where NumPy views an internal temp buffer (`OWNDATA=False`) while numers owns its copy."""
    got, want = check_call(np_fn, nr_fn, args, kwargs, check_flags=False)
    for flag in ("c_contiguous", "f_contiguous", "writeable", "aligned"):
        assert getattr(got.flags, flag) == getattr(want.flags, flag)
    assert [s for s, n in zip(got.strides, got.shape) if n > 1] == [
        s for s, n in zip(want.strides, want.shape) if n > 1
    ]
    assert not numpy.shares_memory(got, args[0])


def test_reshape_ravel_flatten():
    a = numpy.arange(12.0).reshape(3, 4)
    for target in ((2, 6), (2, -1, 3), 12):
        assert numers.reshape._in_rust(ours(a), target)
        check_call(numpy.reshape, numers.reshape, [a, target])
        check_call(lambda x, s=target: x.reshape(s), lambda x, s=target: x.reshape(s), [a])
    check_call(lambda x: x.reshape(2, 6), lambda x: x.reshape(2, 6), [a])
    check_fresh_copy(numpy.reshape, numers.reshape, [a, (4, 3)], {"order": "F"})
    check_fresh_copy(numpy.reshape, numers.reshape, [a.T, (2, 6)])
    assert not numers.reshape._in_rust(ours(a.T), 12, copy=False)
    check_call(numpy.reshape, numers.reshape, [a.T, 12], {"copy": False})

    assert numers.ravel._in_rust(ours(a))
    check_call(numpy.ravel, numers.ravel, [a])
    check_call(numpy.ravel, numers.ravel, [a.T])
    check_call(numpy.ravel, numers.ravel, [a], {"order": "F"})
    check_call(lambda x: x.ravel(), lambda x: x.ravel(), [a.T])
    check_call(lambda x: x.flatten(), lambda x: x.flatten(), [a])
    check_call(lambda x: x.flatten("F"), lambda x: x.flatten("F"), [a])


def test_transpose_axes_squeeze_expand_atleast_broadcast():
    a = numpy.arange(24).reshape(2, 3, 4)
    for fn in ("transpose", "permute_dims"):
        assert getattr(numers, fn)._in_rust(ours(a))
        check_call(getattr(numpy, fn), getattr(numers, fn), [a])
        check_call(getattr(numpy, fn), getattr(numers, fn), [a], {"axes": (2, 0, 1)})
    check_call(lambda x: x.transpose(2, 0, 1), lambda x: x.transpose(2, 0, 1), [a])
    check_call(lambda x: x.transpose(), lambda x: x.transpose(), [a])

    assert numers.matrix_transpose._in_rust(ours(a))
    check_call(numpy.matrix_transpose, numers.matrix_transpose, [a])

    assert numers.swapaxes._in_rust(ours(a), 0, 2)
    check_call(numpy.swapaxes, numers.swapaxes, [a, 0, 2])
    check_call(lambda x: x.swapaxes(0, -1), lambda x: x.swapaxes(0, -1), [a])

    assert numers.moveaxis._in_rust(ours(a), 0, -1)
    check_call(numpy.moveaxis, numers.moveaxis, [a, 0, -1])
    check_call(numpy.moveaxis, numers.moveaxis, [a, (0, 2), (2, 0)])

    assert numers.rollaxis._in_rust(ours(a), 2, 0)
    check_call(numpy.rollaxis, numers.rollaxis, [a, 2, 0])

    sq = numpy.zeros((1, 3, 1, 2))
    assert numers.squeeze._in_rust(ours(sq))
    check_call(numpy.squeeze, numers.squeeze, [sq])
    check_call(numpy.squeeze, numers.squeeze, [sq], {"axis": 0})
    check_call(lambda x: x.squeeze((0, 2)), lambda x: x.squeeze((0, 2)), [sq])
    # 0-d squeeze returns plain ndarray
    one = numpy.ones((1, 1))
    check_call(numpy.squeeze, numers.squeeze, [one])

    v = numpy.arange(3)
    assert numers.expand_dims._in_rust(ours(v), 0)
    check_call(numpy.expand_dims, numers.expand_dims, [v, 0])
    check_call(numpy.expand_dims, numers.expand_dims, [v, (0, 2)])

    for fn in ("atleast_1d", "atleast_2d", "atleast_3d"):
        assert getattr(numers, fn)._in_rust(ours(v))
        check_call(getattr(numpy, fn), getattr(numers, fn), [v], check_flags=False)
        check_call(getattr(numpy, fn), getattr(numers, fn), [v, a], check_flags=False)

    assert numers.broadcast_to._in_rust(ours(v), (2, 3), subok=True)
    b_nr = numers.broadcast_to(ours(v), (2, 3), subok=True)
    b_np = numpy.broadcast_to(v, (2, 3), subok=True)
    check_one(b_nr, b_np)

    assert numers.broadcast_arrays._in_rust(ours(v), ours(numpy.ones((2, 1))), subok=True)
    ba_nr = numers.broadcast_arrays(ours(v), ours(numpy.ones((2, 1))), subok=True)
    ba_np = numpy.broadcast_arrays(v, numpy.ones((2, 1)), subok=True)
    check_one(ba_nr, ba_np, check_flags=False)

    assert numers.broadcast_shapes._in_rust((2, 1), (1, 3), 3)
    assert numers.broadcast_shapes((2, 1), (1, 3), 3) == numpy.broadcast_shapes((2, 1), (1, 3), 3)


def test_join_and_split():
    a = numpy.arange(6).reshape(2, 3)
    b = numpy.arange(6, 12).reshape(2, 3)
    c = numpy.arange(4).reshape(2, 2)
    for fn in ("concatenate", "concat"):
        assert getattr(numers, fn)._in_rust([ours(a), ours(b)], axis=0)
        check_call(getattr(numpy, fn), getattr(numers, fn), [[a, b]], {"axis": 0})
        check_call(getattr(numpy, fn), getattr(numers, fn), [[a, c]], {"axis": 1})
        check_call(getattr(numpy, fn), getattr(numers, fn), [[a, c]], {"axis": None})

    assert numers.stack._in_rust([ours(a), ours(b)], axis=1)
    check_call(numpy.stack, numers.stack, [[a, b]], {"axis": 1})

    v1 = numpy.arange(3)
    v2 = numpy.arange(3, 6)
    for fn in ("vstack", "hstack", "dstack", "column_stack"):
        assert getattr(numers, fn)._in_rust([ours(v1), ours(v2)])
        check_call(getattr(numpy, fn), getattr(numers, fn), [[v1, v2]])
        check_call(getattr(numpy, fn), getattr(numers, fn), [[a, b]])

    # Mixed dtype promotion in concatenate
    f = numpy.ones((2, 3), dtype=numpy.float32)
    check_call(numpy.concatenate, numers.concatenate, [[a, f]], {"axis": 0})

    # block
    b11, b12 = numpy.ones((2, 2)), numpy.zeros((2, 1))
    b2 = numpy.full((1, 3), 5.0)
    assert numers.block._in_rust([[ours(b11), ours(b12)], [ours(b2)]])
    check_call(numpy.block, numers.block, [[[b11, b12], [b2]]])

    # split / array_split / hsplit / vsplit / dsplit / unstack
    s3 = numpy.arange(24).reshape(2, 3, 4)
    assert numers.split._in_rust(ours(s3), 2, axis=2)
    check_call(numpy.split, numers.split, [s3, 2], {"axis": 2})
    check_call(numpy.split, numers.split, [s3, [1, 3]], {"axis": 2})
    assert numers.array_split._in_rust(ours(s3), 3, axis=2)
    check_call(numpy.array_split, numers.array_split, [s3, 3], {"axis": 2})
    assert numers.hsplit._in_rust(ours(s3), 3)
    check_call(numpy.hsplit, numers.hsplit, [s3, 3])
    assert numers.vsplit._in_rust(ours(s3), 2)
    check_call(numpy.vsplit, numers.vsplit, [s3, 2])
    assert numers.dsplit._in_rust(ours(s3), 2)
    check_call(numpy.dsplit, numers.dsplit, [s3, 2])
    assert numers.unstack._in_rust(ours(s3), axis=1)
    check_call(numpy.unstack, numers.unstack, [s3], {"axis": 1})


def test_flip_rot90_roll_repeat_tile_queries():
    a = numpy.arange(12).reshape(3, 4)
    assert numers.flip._in_rust(ours(a))
    check_call(numpy.flip, numers.flip, [a])
    check_call(numpy.flip, numers.flip, [a], {"axis": 1})
    assert numers.fliplr._in_rust(ours(a))
    check_call(numpy.fliplr, numers.fliplr, [a])
    assert numers.flipud._in_rust(ours(a))
    check_call(numpy.flipud, numers.flipud, [a])
    assert numers.rot90._in_rust(ours(a), 1)
    for k in (-1, 0, 1, 2, 3):
        check_call(numpy.rot90, numers.rot90, [a, k])

    assert numers.roll._in_rust(ours(a), 3)
    check_fresh_copy(numpy.roll, numers.roll, [a, 3])
    check_call(numpy.roll, numers.roll, [a, -2], {"axis": 1})

    assert numers.repeat._in_rust(ours(a), 2, axis=0)
    check_call(numpy.repeat, numers.repeat, [a, 2])
    check_call(numpy.repeat, numers.repeat, [a, [1, 2, 3]], {"axis": 0})
    check_call(lambda x: x.repeat(3, axis=1), lambda x: x.repeat(3, axis=1), [a])

    assert numers.tile._in_rust(ours(a), (2, 3))
    check_fresh_copy(numpy.tile, numers.tile, [a, (2, 3)])
    check_fresh_copy(numpy.tile, numers.tile, [a, 2])

    assert numers.ndim._in_rust(ours(a))
    assert numers.shape._in_rust(ours(a))
    assert numers.size._in_rust(ours(a))
    check_call(numpy.ndim, numers.ndim, [a])
    check_call(numpy.shape, numers.shape, [a])
    check_call(numpy.size, numers.size, [a])
    check_call(numpy.size, numers.size, [a], {"axis": 1})
