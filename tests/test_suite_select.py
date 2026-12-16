"""Regressions from NumPy's test suite: Python numbers, along-axis walks, order and views."""

import numpy
import pytest

import numers


def test_python_numbers_keep_their_value():
    # Python ints and floats used to read as 0 wherever nothing settled their type first.
    assert numers.array(1.5, ndmin=1).tolist() == [1.5]
    assert numers.unravel_index._in_rust(2, (2, 2))
    assert numers.unravel_index(2, (2, 2)) == (1, 0)
    assert numers.ravel_multi_index([5, 1, -1, 2], (4, 3, 7, 12), mode="wrap") == 1 * 252 + 84 + 6 * 12 + 2
    conditions, choices = [numpy.array(True), numpy.array([False, True, False])], [1, numpy.arange(12).reshape(4, 3)]
    assert numers.select._in_rust(conditions, choices)
    assert (numers.select(conditions, choices) == 1).all()
    x = numers.array([1, 2, 3])
    numers.putmask(x, [True, False, True], -1)
    assert x.tolist() == [-1, 2, -1]
    i = numers.zeros(1, dtype=numpy.intp)
    i.put(0, -1)
    assert i.tolist() == [-1]


def test_index_sizes_must_fit_intp():
    with pytest.raises(ValueError):
        numers.unravel_index(1, (2**32 - 1, 2**31 + 1))
    half = numpy.iinfo(numpy.intp).max // 2
    assert numers.ravel_multi_index(([0], [0]), (half, 2)).tolist() == [0]
    with pytest.raises(ValueError):
        numers.ravel_multi_index(([0], [0]), (half + 1, 2))


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_along_axis_walks_every_axis(axis):
    a = numpy.random.default_rng(0).random((3, 4, 5))
    i = numpy.argsort(a, axis=axis)
    assert numers.take_along_axis._in_rust(numers.asarray(a), i, axis=axis)
    numpy.testing.assert_array_equal(numers.take_along_axis(numers.asarray(a), i, axis=axis), numpy.sort(a, axis=axis))
    want, got = a.copy(), numers.asarray(a.copy())
    numpy.put_along_axis(want, i[:1] if axis == 0 else i, -1.0, axis=axis)
    numers.put_along_axis(got, i[:1] if axis == 0 else i, -1.0, axis=axis)
    numpy.testing.assert_array_equal(got, want)


def test_piecewise_list_of_scalars_is_one_condition():
    assert numers.piecewise([1, 2], [True, False], [2, 3]).tolist() == [2, 3]
    assert numers.piecewise([1, 2], [True, False], [2]).tolist() == [2, 0]


def test_insert_scalar_index_moves_values_axis():
    a = numpy.array([[1, 1], [2, 2], [3, 3]])
    for values in ([1, 2, 3], [[1], [2], [3]], [[1, 2, 3]], 7):
        numpy.testing.assert_array_equal(numers.insert(a, 1, values, axis=1), numpy.insert(a, 1, values, axis=1))


def test_insert_delete_keep_fortran_order():
    k = numpy.arange(10).reshape(2, 5, order="F")
    for got, want in [(numers.delete(k, slice(60, None), axis=1), numpy.delete(k, slice(60, None), axis=1)),
                      (numers.delete(k, [0, 3], axis=1), numpy.delete(k, [0, 3], axis=1)),
                      (numers.insert(k, 1, 9, axis=1), numpy.insert(k, 1, 9, axis=1))]:
        numpy.testing.assert_array_equal(got, want)
        assert (got.flags.c_contiguous, got.flags.f_contiguous) == (want.flags.c_contiguous, want.flags.f_contiguous)


def test_fill_diagonal_unequal_dims_raises():
    with pytest.raises(ValueError, match="equal length"):
        numers.fill_diagonal(numers.zeros((3, 3, 7, 3), int), 2)


def test_diag_of_matrix_is_readonly_view():
    d = numers.diag(numers.eye(3))
    assert not d.flags.writeable and not d.flags.owndata


def test_ravel_copies_when_not_contiguous():
    a = numers.arange(10)[::2]
    r = a.ravel()
    assert r.flags.owndata and r.tolist() == [0, 2, 4, 6, 8]
    b = numers.arange(4)
    assert numpy.shares_memory(b.ravel(), b)


def test_non_native_dtype_is_kept():
    assert numers.array([1, 2, 3], ">i4").dtype == numpy.dtype(">i4")
    assert numers.zeros(2, ">f8").dtype == numpy.dtype(">f8")


def test_putmask_a_is_positional_only():
    with pytest.raises(TypeError):
        numers.putmask(a=numers.zeros(2), mask=[0, 1], values=[-1, -2])
