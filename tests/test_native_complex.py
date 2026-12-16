"""Tests proving complex, FFT, and random functions run in the core on DynArray in native mode."""

import numpy
import pytest

import numers
import numers.native as nn
from numers._numers import _ran_in_rust

pytestmark = pytest.mark.skipif(not numers._NATIVE, reason="the core path runs in native mode")


def test_complex_and_fft_run_in_core():
    z = nn.asarray(numpy.array([[1 + 2j, 3 - 1j], [0.5j, -2 + 0j]]))
    x = nn.asarray(numpy.arange(8.0).reshape(2, 4))
    i = nn.asarray(numpy.array([3, -1, 2], dtype=numpy.int16))
    calls = [
        (numers.real, (z,)), (numers.imag, (z,)), (numers.imag, (x,)), (numers.real_if_close, (z,)),
        (numers.angle, (z,)), (numers.angle, (i,)), (numers.iscomplex, (z,)), (numers.isreal, (x,)),
        (numers.iscomplexobj, (z,)), (numers.isrealobj, (x,)), (numers.sort_complex, (z,)),
        (numers.sort_complex, (i,)),
        (numers.fft.fft, (x,)), (numers.fft.ifft, (z,)), (numers.fft.fft2, (z,)), (numers.fft.ifftn, (x,)),
        (numers.fft.rfft, (x,)), (numers.fft.irfft, (z,)), (numers.fft.rfft2, (x,)), (numers.fft.irfftn, (z,)),
        (numers.fft.hfft, (z,)), (numers.fft.ihfft, (x,)), (numers.fft.fftfreq, (8,)),
        (numers.fft.rfftfreq, (8, 0.5)), (numers.fft.fftshift, (x,)), (numers.fft.ifftshift, (i,)),
    ]
    for f, args in calls:
        assert f._in_rust(*args), f.__name__
    assert _ran_in_rust("conjugate", z)
    assert _ran_in_rust("conj", z, out=nn.asarray(numpy.zeros((2, 2), complex)))


def test_complex_results_match_numpy():
    w = numpy.array([[1 + 2j, 3 - 1j, 0j], [0.5j, -2 + 0j, 1e-20j]])[:, ::-1]
    z = nn.asarray(w)
    re = numers.real(z)
    assert type(re) is numers.Array and numpy.shares_memory(numpy.asarray(re), numpy.asarray(z))
    numpy.testing.assert_array_equal(numpy.asarray(re), w.real, strict=True)
    numpy.testing.assert_array_equal(numpy.asarray(numers.imag(z)), w.imag, strict=True)
    numpy.testing.assert_array_equal(numpy.asarray(numers.angle(z, deg=True)), numpy.angle(w, deg=True), strict=True)
    numpy.testing.assert_array_equal(numpy.asarray(numers.sort_complex(z)), numpy.sort_complex(w), strict=True)
    numpy.testing.assert_array_equal(numpy.asarray(numers.conj(z)), w.conj(), strict=True)
    numpy.testing.assert_array_equal(numpy.asarray(z.conj()), w.conj(), strict=True)
    x = numpy.arange(12.0).reshape(3, 4)
    numpy.testing.assert_allclose(numpy.asarray(numers.fft.fftn(nn.asarray(x), axes=(0, 1))), numpy.fft.fftn(x), atol=1e-12)
    numpy.testing.assert_allclose(numpy.asarray(numers.fft.irfft(nn.asarray(x), n=5)), numpy.fft.irfft(x, n=5), atol=1e-12)
    numpy.testing.assert_array_equal(numpy.asarray(numers.fft.fftshift(nn.asarray(x), axes=1)), numpy.fft.fftshift(x, axes=1))


def test_random_arrays_are_ours():
    g, h = numers.random.default_rng(5), numpy.random.default_rng(5)
    for a, b in [(g.random((2, 3)), h.random((2, 3))), (g.integers(0, 9, 4, dtype=numpy.uint8), h.integers(0, 9, 4, dtype=numpy.uint8))]:
        assert type(a) is numers.Array
        numpy.testing.assert_array_equal(numpy.asarray(a), b, strict=True)
    # normal uses Box-Muller in numers (finite + reproducible across identical RNG streams)
    g2 = numers.random.default_rng(5)
    g2.random((2, 3))
    g2.integers(0, 9, 4, dtype=numpy.uint8)
    n1, n2 = g.normal([0.0, 1.0], 2.0), g2.normal([0.0, 1.0], 2.0)
    assert type(n1) is numers.Array and n1.shape == (2,) and n1.dtype == numpy.float64 and not n1._has_view
    assert numpy.all(numpy.isfinite(numpy.asarray(n1)))
    numpy.testing.assert_array_equal(numpy.asarray(n1), numpy.asarray(n2), strict=True)
    m = nn.asarray(numpy.arange(12).reshape(3, 4))
    g.shuffle(m, axis=1)  # whole columns move, as in NumPy
    cols = numpy.asarray(m)
    assert sorted(cols[0].tolist()) == [0, 1, 2, 3] and (cols - cols[0] == numpy.array([[0], [4], [8]])).all()
    p = g.permuted(m, axis=0)
    assert type(p) is numers.Array and sorted(numpy.asarray(p).ravel().tolist()) == list(range(12))
    c = g.choice(m, 2, axis=1)
    assert type(c) is numers.Array and c.shape == (3, 2)
    assert type(g.permutation(m)) is numers.Array
