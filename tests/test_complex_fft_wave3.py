"""Targeted tests for Wave 3 complex number & FFT functions/methods against NumPy."""

import warnings

import numpy
import pytest

import numers
from numers._numers import _ran_in_rust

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


def check_array_or_scalar(got, want, atol=0.0, rtol=0.0, check_flags=True):
    if isinstance(want, tuple):
        assert isinstance(got, tuple) and len(got) == len(want)
        for g, w in zip(got, want, strict=True):
            check_array_or_scalar(g, w, atol=atol, rtol=rtol, check_flags=check_flags)
        return
    if not isinstance(want, numpy.ndarray):
        assert type(got) is type(want)
        numpy.testing.assert_equal(got, want)
        return
    assert type(got) is (numers.Array if want.ndim or NATIVE else numpy.ndarray)
    assert (got.dtype, got.dtype.char, got.shape) == (want.dtype, want.dtype.char, want.shape)
    if check_flags:
        assert str(got.flags) == str(want.flags)
    assert [s for s, n in zip(got.strides, got.shape) if n > 1] == [
        s for s, n in zip(want.strides, want.shape) if n > 1
    ]
    g, w = numpy.asarray(got), want
    if atol == 0.0 and rtol == 0.0:
        numpy.testing.assert_array_equal(g, w, strict=True)
    else:
        numpy.testing.assert_allclose(g, w, rtol=rtol, atol=atol, strict=True)


def check_call(
    np_fn,
    nr_fn,
    args,
    kwargs=None,
    atol=0.0,
    rtol=0.0,
    check_warnings=True,
    check_flags=True,
):
    kwargs = kwargs or {}
    want, want_log = outcome(np_fn, args, kwargs)
    got, got_log = outcome(nr_fn, [ours(a) for a in args], kwargs)
    if check_warnings:
        assert got_log == want_log, f"{getattr(np_fn, '__name__', np_fn)}: {got_log} != {want_log}"
    check_array_or_scalar(got, want, atol=atol, rtol=rtol, check_flags=check_flags)


def test_real_imag_views_and_real_if_close():
    for dt in (numpy.complex64, numpy.complex128):
        c = numpy.array([[1 + 2j, 3 + 4j], [5 + 6j, 7 + 8j]], dtype=dt)
        c_f = numpy.asfortranarray(c)
        for src in (c, c_f, c[:, ::-1]):
            assert numers.real._in_rust(ours(src))
            assert numers.imag._in_rust(ours(src))
            check_call(numpy.real, numers.real, [src], check_flags=False)
            check_call(numpy.imag, numers.imag, [src], check_flags=False)

        c_nr = ours(c.copy())
        r_view = numers.real(c_nr)
        i_view = numers.imag(c_nr)
        assert numpy.shares_memory(c_nr, r_view)
        assert numpy.shares_memory(c_nr, i_view)
        assert r_view.flags.writeable and i_view.flags.writeable
        r_view[0, 1] = 99.0
        i_view[1, 0] = -42.0
        assert c_nr[0, 1].real == 99.0
        assert c_nr[1, 0].imag == -42.0

        # Read-only input preserves writeable=False
        ro = c.copy()
        ro.flags.writeable = False
        ro_nr = ours(ro)
        assert not numers.real(ro_nr).flags.writeable
        assert not numers.imag(ro_nr).flags.writeable

        # real_if_close
        eps = numpy.finfo(dt).eps
        close = numpy.array([1.0 + 10.0 * eps * 1j, 2.0 - 5.0 * eps * 1j], dtype=dt)
        far = numpy.array([1.0 + 1000.0 * eps * 1j, 2.0 + 0j], dtype=dt)
        assert numers.real_if_close._in_rust(ours(close))
        assert numers.real_if_close._in_rust(ours(far))
        check_call(numpy.real_if_close, numers.real_if_close, [close])
        check_call(numpy.real_if_close, numers.real_if_close, [far], check_flags=False)
        far_nr = numers.array(far)
        assert numers.real_if_close(far_nr) is far_nr
        assert str(numers.real_if_close(far_nr).flags) == str(numpy.real_if_close(far).flags)
        check_call(numpy.real_if_close, numers.real_if_close, [far], {"tol": 2000})
        check_call(
            numpy.real_if_close,
            numers.real_if_close,
            [numpy.array([1.0 + 0.25j], dtype=dt)],
            {"tol": 0.5},
            check_flags=False,
        )
        close_nr = ours(close.copy())
        assert numpy.shares_memory(close_nr, numers.real_if_close(close_nr))

    # Non-complex inputs for real / imag / real_if_close
    for dt in (numpy.float32, numpy.float64, numpy.int64):
        r = numpy.array([[1, 2], [3, 4]], dtype=dt, order="F")
        assert numers.real._in_rust(ours(r))
        assert numers.imag._in_rust(ours(r))
        assert numers.real_if_close._in_rust(ours(r))
        check_call(numpy.real, numers.real, [r], check_flags=False)
        check_call(numpy.imag, numers.imag, [r])
        check_call(numpy.real_if_close, numers.real_if_close, [r], check_flags=False)
        r_nr = numers.array(r)
        assert numers.real(r_nr) is r_nr
        assert numers.real_if_close(r_nr) is r_nr


def test_conj_conjugate_and_methods():
    for dt in (numpy.complex64, numpy.complex128):
        c = numpy.array([[1 + 2j, -3 - 0.0j], [0 - 4j, 5 + 6j]], dtype=dt)
        assert _ran_in_rust("conj", c)
        assert _ran_in_rust("conjugate", c)
        check_call(numpy.conj, numers.conj, [c])
        check_call(numpy.conjugate, numers.conjugate, [c])
        check_call(lambda x: x.conj(), lambda x: x.conj(), [c])
        check_call(lambda x: x.conjugate(), lambda x: x.conjugate(), [c])

        # out= and in-place out=
        out_np = numpy.empty_like(c)
        out_nr = numers.empty_like(c)
        assert _ran_in_rust("conj", c, out=out_nr)
        res = numers.conj(ours(c), out=out_nr)
        assert res is out_nr
        numpy.testing.assert_array_equal(numpy.asarray(res), numpy.conj(c))

        c_np = c.copy()
        c_nr = numers.array(c.copy())
        res_in = numers.conj(c_nr, out=c_nr)
        assert res_in is c_nr
        numpy.testing.assert_array_equal(numpy.asarray(res_in), numpy.conj(c_np))

    for dt in (numpy.float32, numpy.float64, numpy.int64):
        r = numpy.array([1, -2, 3], dtype=dt)
        assert _ran_in_rust("conj", r)
        assert _ran_in_rust("conjugate", r)
        check_call(numpy.conj, numers.conj, [r])
        check_call(numpy.conjugate, numers.conjugate, [r])
        r_nr = ours(r.copy())
        assert r_nr.conj() is r_nr
        assert r_nr.conjugate() is r_nr


def test_angle_iscomplex_isreal_obj_sort_complex():
    # angle(-0.0) == +pi, complex & real dtypes, deg=True/False
    r_neg0 = numpy.array([-0.0, 0.0, -1.0, 1.0, numpy.nan], dtype=numpy.float64)
    assert numers.angle._in_rust(ours(r_neg0))
    assert numers.angle(ours(r_neg0))[0] == pytest.approx(numpy.pi)
    check_call(numpy.angle, numers.angle, [r_neg0], atol=1e-15)
    check_call(numpy.angle, numers.angle, [r_neg0], {"deg": True}, atol=1e-13)

    for dt in (numpy.float32, numpy.int64, numpy.complex64, numpy.complex128):
        if numpy.issubdtype(dt, numpy.complexfloating):
            arr = numpy.array(
                [-0.0 + 0.0j, -0.0 - 0.0j, 1 + 1j, -1 - 1j, 0 + 1j, 2 + 0j], dtype=dt
            )
            tol = 1e-6 if dt == numpy.complex64 else 1e-15
        else:
            arr = numpy.array([-2, 0, 3], dtype=dt)
            tol = 1e-6 if dt == numpy.float32 else 1e-15
        assert numers.angle._in_rust(ours(arr))
        check_call(numpy.angle, numers.angle, [arr], atol=tol)
        check_call(numpy.angle, numers.angle, [arr], {"deg": True}, atol=tol * 60)

    # iscomplex / isreal
    for dt in (numpy.complex64, numpy.complex128):
        z = numpy.array([1 + 0j, 1 + 1j, -0.0 - 0.0j, 1 + numpy.nan * 1j], dtype=dt)
        assert numers.iscomplex._in_rust(ours(z))
        assert numers.isreal._in_rust(ours(z))
        check_call(numpy.iscomplex, numers.iscomplex, [z])
        check_call(numpy.isreal, numers.isreal, [z])
    for dt in (numpy.float32, numpy.float64, numpy.int64):
        r = numpy.array([1, 0, -3], dtype=dt)
        assert numers.iscomplex._in_rust(ours(r))
        assert numers.isreal._in_rust(ours(r))
        check_call(numpy.iscomplex, numers.iscomplex, [r], check_flags=False)
        check_call(numpy.isreal, numers.isreal, [r])

    # iscomplexobj / isrealobj return Python bool
    for obj in (
        numpy.array([1 + 0j], dtype=numpy.complex64),
        numpy.array([1 + 0j], dtype=numpy.complex128),
        numpy.array([1.0], dtype=numpy.float32),
        numpy.array([1.0], dtype=numpy.float64),
        numpy.array([1], dtype=numpy.int64),
        numpy.complex64(1),
        numpy.complex128(1),
        numpy.float64(1),
        1 + 0j,
        1.0,
        1,
        True,
    ):
        arg = ours(obj) if isinstance(obj, numpy.ndarray) else obj
        assert numers.iscomplexobj._in_rust(arg)
        assert numers.isrealobj._in_rust(arg)
        got_c = numers.iscomplexobj(arg)
        got_r = numers.isrealobj(arg)
        assert type(got_c) is bool and got_c is numpy.iscomplexobj(obj)
        assert type(got_r) is bool and got_r is numpy.isrealobj(obj)

    # sort_complex: conjugate pairs, NaNs, real inputs
    for dt in (numpy.complex64, numpy.complex128):
        z = numpy.array(
            [
                [1 + 2j, 1 - 2j, complex(numpy.nan, 1.0), complex(1.0, numpy.nan), complex(numpy.nan, numpy.nan), 2 + 0j],
                [3 - 1j, 3 + 1j, -0.0 + 0j, 0 - 1j, -1 + 0j, 0 + 1j],
            ],
            dtype=dt,
        )
        assert numers.sort_complex._in_rust(ours(z))
        check_call(numpy.sort_complex, numers.sort_complex, [z])
    for dt in (numpy.int16, numpy.int64, numpy.float32, numpy.float64):
        r = numpy.array([[5, 1, 3], [2, 6, 4]], dtype=dt)
        assert numers.sort_complex._in_rust(ours(r))
        check_call(numpy.sort_complex, numers.sort_complex, [r])


def test_fft_ifft_1d_and_norms():
    rng = numpy.random.default_rng(123)
    for n_len in (1, 2, 3, 4, 5, 7, 8, 11, 13, 16, 17):
        for dt, atol, rtol in (
            (numpy.float32, 1e-4, 1e-4),
            (numpy.float64, 1e-11, 1e-11),
            (numpy.int64, 1e-11, 1e-11),
            (numpy.complex64, 1e-4, 1e-4),
            (numpy.complex128, 1e-11, 1e-11),
        ):
            if numpy.issubdtype(dt, numpy.complexfloating):
                a = (rng.standard_normal(n_len) + 1j * rng.standard_normal(n_len)).astype(dt)
            elif dt == numpy.int64:
                a = rng.integers(-10, 10, size=n_len, dtype=dt)
            else:
                a = rng.standard_normal(n_len).astype(dt)

            for norm in (None, "backward", "ortho", "forward"):
                assert numers.fft.fft._in_rust(ours(a), norm=norm)
                assert numers.fft.ifft._in_rust(ours(a), norm=norm)
                check_call(numpy.fft.fft, numers.fft.fft, [a], {"norm": norm}, atol=atol, rtol=rtol)
                check_call(numpy.fft.ifft, numers.fft.ifft, [a], {"norm": norm}, atol=atol, rtol=rtol)

    # n padding/cropping & non-default axis & non-contiguous slice
    grid = (rng.standard_normal((4, 6)) + 1j * rng.standard_normal((4, 6)))[:, ::2]
    for ax in (0, 1, -1, -2):
        for n_arg in (None, 2, 7):
            assert numers.fft.fft._in_rust(ours(grid), n=n_arg, axis=ax)
            check_call(
                numpy.fft.fft,
                numers.fft.fft,
                [grid],
                {"n": n_arg, "axis": ax},
                atol=1e-11,
                rtol=1e-11,
                check_flags=False,
            )
            check_call(
                numpy.fft.ifft,
                numers.fft.ifft,
                [grid],
                {"n": n_arg, "axis": ax},
                atol=1e-11,
                rtol=1e-11,
                check_flags=False,
            )


def test_fft2_fftn_rfft_hfft_and_inverses():
    rng = numpy.random.default_rng(456)
    for dt, atol, rtol in (
        (numpy.float32, 1e-4, 1e-4),
        (numpy.float64, 1e-11, 1e-11),
        (numpy.int64, 1e-11, 1e-11),
        (numpy.complex64, 1e-4, 1e-4),
        (numpy.complex128, 1e-11, 1e-11),
    ):
        is_c = numpy.issubdtype(dt, numpy.complexfloating)
        if is_c:
            a2 = (rng.standard_normal((4, 5)) + 1j * rng.standard_normal((4, 5))).astype(dt)
            a3 = (rng.standard_normal((2, 3, 5)) + 1j * rng.standard_normal((2, 3, 5))).astype(dt)
        elif dt == numpy.int64:
            a2 = rng.integers(-5, 5, size=(4, 5), dtype=dt)
            a3 = rng.integers(-5, 5, size=(2, 3, 5), dtype=dt)
        else:
            a2 = rng.standard_normal((4, 5)).astype(dt)
            a3 = rng.standard_normal((2, 3, 5)).astype(dt)

        for norm in ("backward", "ortho", "forward"):
            assert numers.fft.fft2._in_rust(ours(a2), norm=norm)
            assert numers.fft.ifft2._in_rust(ours(a2), norm=norm)
            check_call(numpy.fft.fft2, numers.fft.fft2, [a2], {"norm": norm}, atol=atol, rtol=rtol)
            check_call(numpy.fft.ifft2, numers.fft.ifft2, [a2], {"norm": norm}, atol=atol, rtol=rtol)

            assert numers.fft.fftn._in_rust(ours(a3), norm=norm)
            assert numers.fft.ifftn._in_rust(ours(a3), norm=norm)
            check_call(numpy.fft.fftn, numers.fft.fftn, [a3], {"norm": norm}, atol=atol, rtol=rtol)
            check_call(numpy.fft.ifftn, numers.fft.ifftn, [a3], {"norm": norm}, atol=atol, rtol=rtol)

        # s and axes
        check_call(
            numpy.fft.fft2,
            numers.fft.fft2,
            [a2],
            {"s": (6, 3), "axes": (0, 1)},
            atol=atol,
            rtol=rtol,
        )
        check_call(
            numpy.fft.fftn,
            numers.fft.fftn,
            [a3],
            {"s": (-1, 4), "axes": (0, 2)},
            atol=atol,
            rtol=rtol,
        )

        # Real & Hermitian FFTs
        if not is_c:
            for norm in (None, "backward", "ortho", "forward"):
                assert numers.fft.rfft._in_rust(ours(a2), norm=norm)
                assert numers.fft.rfft2._in_rust(ours(a2), norm=norm)
                assert numers.fft.rfftn._in_rust(ours(a3), norm=norm)
                assert numers.fft.ihfft._in_rust(ours(a2), norm=norm)
                check_call(numpy.fft.rfft, numers.fft.rfft, [a2], {"norm": norm}, atol=atol, rtol=rtol)
                check_call(numpy.fft.rfft2, numers.fft.rfft2, [a2], {"norm": norm}, atol=atol, rtol=rtol)
                check_call(numpy.fft.rfftn, numers.fft.rfftn, [a3], {"norm": norm}, atol=atol, rtol=rtol)
                check_call(numpy.fft.ihfft, numers.fft.ihfft, [a2], {"norm": norm}, atol=atol, rtol=rtol)

            spec2 = numpy.fft.rfft2(a2)
            spec3 = numpy.fft.rfftn(a3)
            for norm in (None, "backward", "ortho", "forward"):
                assert numers.fft.irfft._in_rust(ours(spec2), norm=norm)
                assert numers.fft.irfft2._in_rust(ours(spec2), s=a2.shape, norm=norm)
                assert numers.fft.irfftn._in_rust(ours(spec3), s=a3.shape, axes=(0, 1, 2), norm=norm)
                assert numers.fft.hfft._in_rust(ours(spec2), norm=norm)
                check_call(numpy.fft.irfft, numers.fft.irfft, [spec2], {"norm": norm}, atol=atol, rtol=rtol)
                check_call(numpy.fft.irfft, numers.fft.irfft, [spec2], {"n": 5, "norm": norm}, atol=atol, rtol=rtol)
                check_call(
                    numpy.fft.irfft2,
                    numers.fft.irfft2,
                    [spec2],
                    {"s": a2.shape, "norm": norm},
                    atol=atol,
                    rtol=rtol,
                )
                check_call(
                    numpy.fft.irfftn,
                    numers.fft.irfftn,
                    [spec3],
                    {"s": a3.shape, "axes": (0, 1, 2), "norm": norm},
                    atol=atol,
                    rtol=rtol,
                )
                check_call(numpy.fft.hfft, numers.fft.hfft, [spec2], {"norm": norm}, atol=atol, rtol=rtol)
                check_call(numpy.fft.hfft, numers.fft.hfft, [spec2], {"n": 5, "norm": norm}, atol=atol, rtol=rtol)


def test_fftfreq_rfftfreq_fftshift_ifftshift():
    for n in (1, 4, 5, 8, 11):
        for d in (1.0, 0.25, 2.5):
            assert numers.fft.fftfreq._in_rust(n, d)
            assert numers.fft.rfftfreq._in_rust(n, d)
            check_call(numpy.fft.fftfreq, numers.fft.fftfreq, [n, d], atol=1e-15)
            check_call(numpy.fft.rfftfreq, numers.fft.rfftfreq, [n, d], atol=1e-15)

    for dt in (numpy.int64, numpy.float32, numpy.float64, numpy.complex64, numpy.complex128):
        a = numpy.arange(24).reshape(2, 3, 4).astype(dt)
        a_f = numpy.asfortranarray(a)
        for src in (a, a_f):
            for axes in (None, 1, -1, (0, 2)):
                assert numers.fft.fftshift._in_rust(ours(src), axes=axes)
                assert numers.fft.ifftshift._in_rust(ours(src), axes=axes)
                check_call(numpy.fft.fftshift, numers.fft.fftshift, [src], {"axes": axes})
                check_call(numpy.fft.ifftshift, numers.fft.ifftshift, [src], {"axes": axes})


def test_edge_cases_and_fallbacks():
    # 0-D complex and real
    z0 = numpy.array(3.0 + 4.0j)
    r0 = numpy.array(-0.0)
    check_call(numpy.real, numers.real, [z0])
    check_call(numpy.imag, numers.imag, [z0])
    assert numpy.shares_memory(z0, numers.real(z0))
    assert numpy.shares_memory(z0, numers.imag(z0))
    check_call(numpy.angle, numers.angle, [r0], atol=1e-15)
    check_call(numpy.conj, numers.conj, [z0])
    check_call(numpy.sort_complex, numers.sort_complex, [z0])

    # Empty arrays along untransformed axis or non-empty transform
    empty_2d = numpy.zeros((0, 4), dtype=numpy.complex128)
    assert numers.fft.fft._in_rust(ours(empty_2d), axis=1)
    check_call(numpy.fft.fft, numers.fft.fft, [empty_2d], {"axis": 1})
    assert numers.fft.fftshift._in_rust(ours(empty_2d))
    check_call(numpy.fft.fftshift, numers.fft.fftshift, [empty_2d])

    # Complex input to rfft / ihfft raises TypeError via fallback
    c = numpy.array([1 + 2j, 3 + 4j])
    assert not numers.fft.rfft._in_rust(ours(c))
    assert not numers.fft.ihfft._in_rust(ours(c))
    check_call(numpy.fft.rfft, numers.fft.rfft, [c])
    check_call(numpy.fft.ihfft, numers.fft.ihfft, [c])

    # Invalid norm, n=0, fftfreq n=0/d=0, and bool conj fallback
    assert not numers.fft.fft._in_rust(ours(c), norm="bad")
    check_call(numpy.fft.fft, numers.fft.fft, [c], {"norm": "bad"})
    check_call(numpy.fft.fft, numers.fft.fft, [c], {"n": 0})
    check_call(numpy.fft.fftfreq, numers.fft.fftfreq, [0])
    check_call(numpy.fft.rfftfreq, numers.fft.rfftfreq, [4, 0.0])
    b = numpy.array([True, False])
    assert not _ran_in_rust("conj", b)
    check_call(numpy.conj, numers.conj, [b])

    # DeprecationWarning on fftn with s without axes matches NumPy via fallback
    grid = numpy.ones((3, 3))
    check_call(numpy.fft.fftn, numers.fft.fftn, [grid], {"s": (4, 4)}, atol=1e-12)

