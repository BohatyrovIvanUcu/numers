"""Tests proving shape, view, index, and sort operations run in the core on DynArray."""

import numpy
import pytest

import numers
import numers.native as nn


@pytest.mark.skipif(not numers._NATIVE, reason="core shape/index/sort path runs in native mode")
def test_shape_index_sort_run_in_core():
    from numers._numers import _shape_by_core

    a = nn.arange(12.0).reshape(3, 4)
    b = nn.arange(12.0).reshape(3, 4)
    v = nn.arange(3.0)
    s3 = nn.arange(24.0).reshape(2, 3, 4)
    idx = nn.asarray(numpy.array([0, 2], dtype=numpy.int64))
    vals = nn.asarray(numpy.array([3.0, 1.0, 2.0, 2.0]))
    sorted_vals = nn.asarray(numpy.array([1.0, 2.0, 3.0]))

    for name, args, kwargs in [
        ("reshape", (a, (2, 6)), {}),
        ("ravel", (a,), {}),
        ("flatten", (a,), {}),
        ("transpose", (a,), {}),
        ("permute_dims", (a,), {"axes": (1, 0)}),
        ("matrix_transpose", (a,), {}),
        ("swapaxes", (a, 0, 1), {}),
        ("moveaxis", (s3, 0, -1), {}),
        ("rollaxis", (s3, 2, 0), {}),
        ("squeeze", (a.reshape(1, 3, 4, 1),), {}),
        ("expand_dims", (a, 0), {}),
        ("atleast_1d", (v,), {}),
        ("atleast_2d", (v,), {}),
        ("atleast_3d", (v,), {}),
        ("broadcast_to", (v, (2, 3)), {}),
        ("broadcast_arrays", (v, nn.ones((2, 1))), {}),
        ("broadcast_shapes", ((2, 1), (1, 3)), {}),
        ("concatenate", ([a, b],), {"axis": 0}),
        ("concat", ([a, b],), {"axis": 1}),
        ("stack", ([a, b],), {"axis": 0}),
        ("vstack", ([v, v],), {}),
        ("hstack", ([v, v],), {}),
        ("dstack", ([a, b],), {}),
        ("column_stack", ([v, v],), {}),
        ("block", ([[a, b]],), {}),
        ("split", (s3, 2), {"axis": 2}),
        ("array_split", (s3, 3), {"axis": 2}),
        ("hsplit", (s3, 3), {}),
        ("vsplit", (s3, 2), {}),
        ("dsplit", (s3, 2), {}),
        ("unstack", (s3,), {"axis": 1}),
        ("flip", (a,), {}),
        ("fliplr", (a,), {}),
        ("flipud", (a,), {}),
        ("rot90", (a, 1), {}),
        ("roll", (a, 2), {"axis": 1}),
        ("repeat", (a, 2), {"axis": 0}),
        ("tile", (a, (2, 2)), {}),
        ("ndim", (a,), {}),
        ("shape", (a,), {}),
        ("size", (a,), {}),
        ("take", (v, idx), {}),
        ("nonzero", (a,), {}),
        ("flatnonzero", (a,), {}),
        ("count_nonzero", (a,), {}),
        ("bincount", (idx,), {}),
        ("histogram", (vals, 2), {}),
        ("sort", (vals,), {}),
        ("argsort", (vals,), {}),
        ("partition", (vals, 1), {}),
        ("argpartition", (vals, 1), {}),
        ("cumsum", (vals,), {}),
        ("cumprod", (vals,), {}),
        ("searchsorted", (sorted_vals, vals), {}),
        ("median", (vals,), {}),
        ("percentile", (vals, 50.0), {}),
        ("quantile", (vals, [0.25, 0.75]), {}),
        ("unique", (vals,), {"return_counts": True}),
    ]:
        assert _shape_by_core(name, *args, **kwargs), (name, args, kwargs)

    # Fallback cases return False
    assert not _shape_by_core("reshape", a.T, 12, copy=False)
    assert not _shape_by_core("sort", vals, kind="stable")
    assert not _shape_by_core("searchsorted", sorted_vals, vals, sorter=idx)
    assert not _shape_by_core("histogram", vals, 2, density=True)
    assert not _shape_by_core("reshape", nn.array(["a", "b", "c", "d"]), (2, 2))
    assert not _shape_by_core("reshape", numpy.ma.array([1.0, 2.0], mask=[0, 1]), (2, 1))


@pytest.mark.skipif(not numers._NATIVE, reason="core shape/index/sort path runs in native mode")
def test_views_share_storage_and_skip_numpy_view():
    a = nn.arange(12.0).reshape(3, 4)
    v = nn.arange(3.0).reshape(3)

    views = [
        numers.reshape(a, (2, 6)),
        numers.ravel(a),
        numers.transpose(a),
        numers.permute_dims(a, (1, 0)),
        numers.matrix_transpose(a),
        numers.swapaxes(a, 0, 1),
        numers.moveaxis(a, 0, 1),
        numers.rollaxis(a, 1, 0),
        numers.squeeze(a.reshape(1, 3, 4, 1)),
        numers.expand_dims(a, 0),
        numers.flip(a),
        numers.fliplr(a),
        numers.flipud(a),
        numers.rot90(a, 1),
        *numers.split(a, 2, axis=1),
        *numers.array_split(a, 3, axis=1),
        *numers.hsplit(a, 2),
        *numers.vsplit(a, 3),
        *numers.unstack(a, axis=0),
    ]
    for view in views:
        assert type(view) is nn.Array
        assert view._same_storage(a)
        assert not view._owns
        assert not view._has_view

    b = numers.broadcast_to(v, (2, 3))
    assert b._same_storage(v) and not b._owns and not b.writeable and not b._has_view
    with pytest.raises(ValueError):
        b[0, 0] = 99.0

    ba = numers.broadcast_arrays(v, nn.ones((2, 1)))
    assert ba[0]._same_storage(v) and not ba[0].writeable and not ba[0]._has_view

    # Copies do not share storage and own their data.
    for copied in (
        a.flatten(),
        numers.ravel(a.T),
        numers.reshape(a.T, (12,)),
        numers.concatenate([a, a]),
        numers.roll(a, 1, axis=0),
        numers.repeat(a, 2, axis=0),
        numers.tile(a, (2, 1)),
    ):
        assert type(copied) is nn.Array
        assert not copied._same_storage(a)
        assert copied._owns
        assert not copied._has_view

    assert not a._has_view
    assert not v._has_view


@pytest.mark.skipif(not numers._NATIVE, reason="core shape/index/sort path runs in native mode")
def test_index_and_sort_on_native_arrays():
    a = nn.array([3.0, 1.0, 4.0, 1.0, 5.0]).copy()
    mask = a > 2.0
    picked = a[mask]
    assert type(picked) is nn.Array and picked.tolist() == [3.0, 4.0, 5.0]

    idx = nn.array([4, 0, 2]).copy()
    indexed = a[idx]
    assert type(indexed) is nn.Array and indexed.tolist() == [5.0, 3.0, 4.0]

    b = a.copy()
    b[b > 2.0] = -1.0
    assert b.tolist() == [-1.0, 1.0, -1.0, 1.0, -1.0]

    c = a.copy()
    c.sort()
    assert c.tolist() == [1.0, 1.0, 3.0, 4.0, 5.0]
    assert a.argsort().tolist() == [1, 3, 0, 2, 4]
    assert a.cumsum().tolist() == [3.0, 4.0, 8.0, 9.0, 14.0]
    assert not a._has_view and not mask._has_view and not idx._has_view
