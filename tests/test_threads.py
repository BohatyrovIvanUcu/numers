"""Large arrays are split between threads: the same bits and the same warnings as NumPy."""
import warnings

import numpy
import pytest

import numers

N = 1 << 21


def caught(f):
    with warnings.catch_warnings(record=True) as w, numpy.errstate(all="warn"):
        warnings.simplefilter("always")
        r = f()
    return numpy.asarray(r), sorted(str(m.message) for m in w)


@pytest.mark.parametrize("at", [0, N // 2 + 3, N - 1])
def test_warnings_from_every_thread(at):
    a, b = numpy.ones(N), numpy.ones(N)
    a[at], b[at] = 1000, 0
    for f in [lambda x, y: numpy.exp(x), numpy.divide, lambda x, y: numpy.sum(x * 1e306)]:
        want = caught(lambda: f(a, b))
        got = caught(lambda: f(a.view(numers.Array), b.view(numers.Array)))
        assert want[1] and want[1] == got[1]
        assert numpy.array_equal(want[0], got[0])


def test_sums_are_numpys():
    a = numpy.random.default_rng(0).standard_normal(N + 12345)
    # Not one run of elements: NumPy sums pieces of 8192 through a buffer.
    blocks = [a[:-2].reshape(-1, 5)[:, 1:], a[: 64 * 64 * 8].reshape(64, 64, 8)[:, :, 1:], a[:7000].reshape(-1, 7)[:, 1:]]
    for x in [a, a[::3], *blocks]:
        for f in [numpy.sum, numpy.mean, numpy.var, numpy.std]:
            assert f(x.view(numers.Array)) == f(x), f
    assert numpy.sum(blocks[0].astype("f").view(numers.Array)) == numpy.sum(blocks[0].astype("f"))
    # NumPy's buffer holds whole rows: 8190 elements for rows of 7.
    y = numpy.random.default_rng(1).standard_normal((64, 64, 8))[:, :, 1:]
    assert numpy.sum(y.view(numers.Array)) == numpy.sum(y)
    assert numpy.array_equal(numpy.tanh(a.view(numers.Array)), numers.tanh(a.view(numers.Array)[::-1])[::-1])
