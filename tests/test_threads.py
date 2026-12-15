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
    for x in [a, a[::3]]:
        assert numpy.sum(x.view(numers.Array)) == numpy.sum(x)
    assert numpy.array_equal(numpy.tanh(a.view(numers.Array)), numers.tanh(a.view(numers.Array)[::-1])[::-1])
