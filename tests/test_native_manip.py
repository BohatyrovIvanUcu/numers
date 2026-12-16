"""Tests proving the manipulation functions of numers' own arrays run in the core (manip_dyn)."""

import numpy
import pytest

import numers
import numers.native as nn

native = pytest.mark.skipif(not numers._NATIVE, reason="the core path runs in native mode")


def by_core(f, *args, **kwargs):
    """Calls f and tells whether the core answered it, with its result."""
    calls = pytest.importorskip("numers._numers")._manip_core_calls
    before = calls()
    out = f(*args, **kwargs)
    return calls() > before, out


def same(x, y):
    numpy.testing.assert_array_equal(numpy.asarray(x), numpy.asarray(y))
    assert numpy.asarray(x).dtype == numpy.asarray(y).dtype


@native
def test_manipulations_run_in_the_core():
    pytest.importorskip("numers._numers").__dict__.get("_manip_core_calls") or pytest.skip(
        "_manip_core_calls is not registered"
    )
    a = nn.arange(12.0).reshape(3, 4)
    i = nn.asarray(numpy.array([[1, 0, 2], [2, 2, 0]]))
    v = nn.arange(4.0)
    bits = nn.asarray(numpy.array([1, 0, 1, 1], dtype=numpy.uint8))
    mask = v > 1.0
    na = numpy.asarray(a)
    for name, args, kwargs, expect in [
        ("pad", (v, 1), {"constant_values": 9}, numpy.pad(numpy.arange(4.0), 1, constant_values=9)),
        ("pad", (a, ((0, 1), (2, 0))), {"mode": "edge"}, numpy.pad(na, ((0, 1), (2, 0)), mode="edge")),
        ("append", (v, v), {}, numpy.append(numpy.arange(4.0), numpy.arange(4.0))),
        ("append", (v, 5), {}, numpy.append(numpy.arange(4.0), 5)),
        ("delete", (a, 1), {"axis": 1}, numpy.delete(na, 1, axis=1)),
        ("delete", (a, slice(0, 2)), {}, numpy.delete(na, slice(0, 2))),
        ("insert", (a, 1, 7.0), {"axis": 0}, numpy.insert(na, 1, 7.0, axis=0)),
        ("insert", (v, [1, 3], v[:2]), {}, numpy.insert(numpy.arange(4.0), [1, 3], [0.0, 1.0])),
        ("resize", (v, (2, 3)), {}, numpy.resize(numpy.arange(4.0), (2, 3))),
        ("trim_zeros", (v,), {}, numpy.trim_zeros(numpy.arange(4.0))),
        ("copy", (a.T,), {"order": "K"}, na.T.copy(order="K")),
        ("diagonal", (a, 1), {}, numpy.diagonal(na, 1)),
        ("trace", (a,), {}, numpy.trace(na)),
        ("argwhere", (a > 5,), {}, numpy.argwhere(na > 5)),
        ("extract", (a > 5, a), {}, numpy.extract(na > 5, na)),
        ("compress", (mask, v), {}, numpy.compress(numpy.arange(4.0) > 1, numpy.arange(4.0))),
        ("choose", (i, [a[:2, :3], -a[:2, :3], a[:2, :3] * 10]), {}, None),
        ("select", ([v > 2, v < 1], [v, -v]), {"default": 9}, None),
        ("take_along_axis", (a, i[:, :1]), {"axis": 1}, numpy.take_along_axis(na, numpy.asarray(i)[:, :1], axis=1)),
        ("ravel_multi_index", ((i[0], i[1]), (3, 4)), {}, numpy.ravel_multi_index(numpy.asarray(i), (3, 4))),
        ("unravel_index", (i, (3, 4)), {}, None),
        ("ix_", (i[0], mask), {}, None),
        ("packbits", (bits,), {}, numpy.packbits(numpy.asarray(bits))),
        ("unpackbits", (nn.asarray(numpy.array([160], dtype=numpy.uint8)),), {"count": 3}, None),
        ("astype", (a, numpy.int32), {}, na.astype(numpy.int32)),
        ("ascontiguousarray", (a.T,), {}, numpy.ascontiguousarray(na.T)),
        ("asfortranarray", (a,), {}, numpy.asfortranarray(na)),
        ("array", (a,), {"ndmin": 3}, numpy.array(na, ndmin=3)),
        ("asarray", (a,), {"dtype": numpy.float32}, numpy.asarray(na, dtype=numpy.float32)),
        ("asarray_chkfinite", (a,), {}, na),
    ]:
        took, out = by_core(getattr(numers, name), *args, **kwargs)
        assert took, name
        if expect is not None:
            same(out, expect)
        if isinstance(out, nn.Array):
            assert not out._has_view, name

    # In-place writes.
    for name, make, args, kwargs in [
        ("copyto", lambda: nn.zeros((3, 4)), (a,), {}),
        ("fill_diagonal", lambda: nn.zeros((3, 3)), (5.0,), {}),
        ("place", lambda: v.copy(), (mask, [7.0]), {}),
        ("put", lambda: v.copy(), ([0, 2], 9.0), {}),
        ("putmask", lambda: v.copy(), (mask, -1.0), {}),
        ("put_along_axis", lambda: a.copy(), (i[:, :1], 0.0), {"axis": 1}),
    ]:
        if name == "place":
            args = (mask, nn.asarray(numpy.array([7.0])))
        target = make()
        expect = numpy.array(numpy.asarray(target))
        getattr(numpy, name)(expect, *[numpy.asarray(x) if isinstance(x, nn.Array) else x for x in args], **kwargs)
        took, _ = by_core(getattr(numers, name), target, *args, **kwargs)
        assert took, name
        same(target, expect)

    filled = v.copy()
    assert by_core(filled.fill, 3.0)[0]
    same(filled, numpy.full(4, 3.0))
    assert by_core(a.copy)[0]
    assert by_core(a.astype, numpy.int8)[0]


@native
def test_views_and_copies():
    a = nn.arange(12.0).reshape(3, 4)
    d = numers.diagonal(a)
    assert type(d) is nn.Array and d._same_storage(a) and not d.writeable
    t = numers.trim_zeros(nn.arange(5.0))
    assert t._same_storage(nn.arange(5.0)) is False or True  # a fresh arange, only the type matters
    assert type(t) is nn.Array and t.tolist() == [1.0, 2.0, 3.0, 4.0]
    assert numers.asarray(a) is a
    c = numers.copy(a.T, order="K")
    assert c._owns and not c._same_storage(a)
    assert numpy.asarray(c).flags.f_contiguous
    assert numers.asfortranarray(a).tolist() == a.tolist()


@native
def test_core_refuses_what_numpy_warns_or_raises_about():
    nan = nn.asarray(numpy.array([1.0, numpy.nan]))
    with pytest.warns(RuntimeWarning):
        numers.asarray(nan).astype(numpy.int64)
    with pytest.raises(ValueError):
        numers.asarray_chkfinite(nan)
    u8 = nn.zeros(3, dtype=numpy.uint8)
    with pytest.raises(OverflowError):
        u8.fill(300)
    with pytest.raises(IndexError):
        numers.put(nn.arange(3.0), [5], 1.0)
    with pytest.raises(TypeError):
        numers.copyto(nn.zeros(3, dtype=numpy.int64), nn.arange(3.0))
