"""Targeted tests for Wave 4: `random.default_rng`, `SeedSequence`, `PCG64`, and all 44 `Generator` methods."""

import numpy
import pytest

import numers


def test_default_rng_and_pcg64_bit_exact():
    assert numers.random.default_rng._in_rust(42)
    assert numers.random.default_rng._in_rust()
    assert numers.random.default_rng._in_rust([1, 2, 3])
    assert numers.random.default_rng._in_rust(numpy.array([7, 8], dtype=numpy.int32))

    # Re-wrapping existing Generator returns the same instance.
    g0 = numers.random.default_rng(42)
    assert isinstance(g0, numpy.random.Generator) and g0._rust is not None
    assert numers.random.default_rng(g0) is g0

    # Bit-for-bit PCG64 state, raw stream, bytes, random, uniform, integers, and spawn.
    np_g = numpy.random.default_rng(42)
    nr_g = numers.random.default_rng(42)
    assert nr_g.bit_generator.state == np_g.bit_generator.state
    numpy.testing.assert_array_equal(
        numpy.asarray(nr_g.bit_generator.random_raw(10)),
        np_g.bit_generator.random_raw(10),
        strict=True,
    )

    assert numers.random.default_rng(42).bytes(32) == numpy.random.default_rng(42).bytes(32)

    nr_r = numers.random.default_rng(42).random(10)
    np_r = numpy.random.default_rng(42).random(10)
    assert type(nr_r) is numers.Array
    numpy.testing.assert_array_equal(numpy.asarray(nr_r), np_r, strict=True)

    nr_f32 = numers.random.default_rng(42).random((2, 3), dtype=numpy.float32)
    np_f32 = numpy.random.default_rng(42).random((2, 3), dtype=numpy.float32)
    assert type(nr_f32) is numers.Array and nr_f32.dtype == numpy.float32
    numpy.testing.assert_array_equal(numpy.asarray(nr_f32), np_f32, strict=True)

    nr_u = numers.random.default_rng(42).uniform(-3.0, 5.0, (4, 4))
    np_u = numpy.random.default_rng(42).uniform(-3.0, 5.0, (4, 4))
    assert type(nr_u) is numers.Array
    numpy.testing.assert_array_equal(numpy.asarray(nr_u), np_u, strict=True)

    for kw in (
        {"low": 0, "high": 100, "size": 10},
        {"low": -50, "high": 50, "size": (3, 4), "dtype": numpy.int32},
        {"low": 0, "high": 10, "size": 10, "endpoint": True},
        {"low": 0, "high": 2**40, "size": 5},
    ):
        g_nr = numers.random.default_rng(42).integers(**kw)
        g_np = numpy.random.default_rng(42).integers(**kw)
        assert type(g_nr) is numers.Array and g_nr.dtype == g_np.dtype
        numpy.testing.assert_array_equal(numpy.asarray(g_nr), g_np, strict=True)

    # Spawn reproduces exact NumPy child streams.
    nr_children = numers.random.default_rng(42).spawn(3)
    np_children = numpy.random.default_rng(42).spawn(3)
    for c_nr, c_np in zip(nr_children, np_children, strict=True):
        numpy.testing.assert_array_equal(numpy.asarray(c_nr.random(5)), c_np.random(5), strict=True)


def test_core_methods_out_choice_permutation_shuffle():
    g = numers.random.default_rng(123)

    # 0-d tuple size produces a 0-d array (plain numpy.ndarray next to the subclass); None a Python scalar.
    assert isinstance(g.random(), float)
    z0 = g.random(())
    assert type(z0) is (numpy.ndarray if issubclass(numers.Array, numpy.ndarray) else numers.Array) and z0.shape == ()

    # out= buffer works across random, standard_normal, standard_exponential, standard_gamma, permuted.
    buf = numers.asarray(numpy.empty((2, 3), dtype=numpy.float64))
    ret = g.random(out=buf)
    assert ret is buf and numpy.all((numpy.asarray(buf) >= 0.0) & (numpy.asarray(buf) < 1.0))

    # choice, permutation, permuted, shuffle
    picks = g.choice(10, size=5, replace=False)
    assert type(picks) is numers.Array and len(set(numpy.asarray(picks).tolist())) == 5
    wpicks = g.choice(["a", "b", "c"], size=100, p=[0.1, 0.2, 0.7]) if False else g.choice(numpy.array([10, 20, 30]), size=200, p=[0.0, 0.2, 0.8])
    assert type(wpicks) is numers.Array and 10 not in numpy.asarray(wpicks)

    p = g.permutation(10)
    assert sorted(numpy.asarray(p).tolist()) == list(range(10))

    mat = numers.asarray(numpy.arange(12).reshape(3, 4))
    pm = g.permuted(mat, axis=1)
    assert type(pm) is numers.Array and pm.shape == (3, 4)
    for r in range(3):
        assert sorted(numpy.asarray(pm)[r].tolist()) == list(range(r * 4, r * 4 + 4))

    orig = mat.copy()
    g.shuffle(orig, axis=0)
    assert sorted(numpy.asarray(orig).ravel().tolist()) == list(range(12))


def test_all_44_methods_and_distributions():
    np_ref = numpy.random.default_rng(0)
    expected_methods = {m for m in dir(np_ref) if not m.startswith("_") and callable(getattr(np_ref, m))}
    g = numers.random.default_rng(999)
    missing = {m for m in expected_methods if not hasattr(g, m)}
    assert not missing, f"Missing Generator methods: {missing}"

    # Verify discrete distributions (9)
    assert 0 <= g.binomial(10, 0.5) <= 10
    assert g.binomial(50, 0.4, size=(4, 5)).shape == (4, 5)
    assert g.geometric(0.5) >= 1
    assert 0 <= g.hypergeometric(10, 15, 8) <= 8
    assert g.logseries(0.6) >= 1
    mn = g.multinomial(20, [0.2, 0.3, 0.5], size=(2, 3))
    assert type(mn) is numers.Array and mn.shape == (2, 3, 3) and numpy.all(numpy.asarray(mn).sum(axis=-1) == 20)
    mh = g.multivariate_hypergeometric([10, 20, 30], 15, size=4)
    assert mh.shape == (4, 3) and numpy.all(numpy.asarray(mh).sum(axis=-1) == 15)
    assert g.negative_binomial(5, 0.5) >= 0
    assert g.poisson(3.5, size=(3, 3)).shape == (3, 3)
    assert g.zipf(2.5) >= 1

    # Verify continuous & multivariate distributions (27) + broadcasting
    assert isinstance(g.standard_normal(), float)
    norm_arr = g.normal(loc=[0.0, 10.0], scale=[[1.0], [2.0]], size=(3, 2, 2))
    assert type(norm_arr) is numers.Array and norm_arr.shape == (3, 2, 2)
    assert isinstance(g.standard_exponential(), float)
    assert g.exponential(2.0, size=10).shape == (10,)
    assert g.standard_gamma(2.5, size=10).shape == (10,)
    assert g.gamma(2.0, 3.0) >= 0.0
    assert 0.0 <= g.beta(2.0, 3.0) <= 1.0
    assert g.chisquare(4.0) >= 0.0
    d = g.dirichlet([1.0, 2.0, 3.0], size=5)
    assert d.shape == (5, 3) and numpy.allclose(numpy.asarray(d).sum(axis=-1), 1.0)
    assert g.f(3.0, 5.0) > 0.0
    assert isinstance(g.gumbel(0.0, 1.0), float)
    assert isinstance(g.laplace(0.0, 1.0), float)
    assert isinstance(g.logistic(0.0, 1.0), float)
    assert g.lognormal(0.0, 1.0) > 0.0
    mvn = g.multivariate_normal([1.0, -1.0], [[1.0, 0.5], [0.5, 2.0]], size=2000)
    assert type(mvn) is numers.Array and mvn.shape == (2000, 2)
    assert numpy.allclose(numpy.asarray(mvn).mean(axis=0), [1.0, -1.0], atol=0.15)
    assert g.noncentral_chisquare(3.0, 2.0) >= 0.0
    assert g.noncentral_f(3.0, 5.0, 2.0) >= 0.0
    assert g.pareto(2.0) >= 0.0
    assert 0.0 <= g.power(2.0) <= 1.0
    assert g.rayleigh(1.5) >= 0.0
    assert isinstance(g.standard_cauchy(), float)
    assert isinstance(g.standard_t(5.0), float)
    tri = g.triangular(-1.0, 0.0, 2.0, size=50)
    assert numpy.all((numpy.asarray(tri) >= -1.0) & (numpy.asarray(tri) <= 2.0))
    assert -numpy.pi <= g.vonmises(0.0, 2.0) <= numpy.pi
    assert g.wald(1.0, 2.0) > 0.0
    assert g.weibull(1.5) >= 0.0

    # Validation checks
    with pytest.raises(ValueError):
        g.normal(0.0, -1.0)
    with pytest.raises(ValueError):
        g.binomial(5, 1.5)
    with pytest.raises(ValueError):
        g.integers(10, 5)
