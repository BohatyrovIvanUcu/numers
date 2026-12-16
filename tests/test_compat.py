"""`import numers as np` must behave like `import numpy as np`."""

import copy
import inspect
import multiprocessing as mp
import pickle
import subprocess
import sys

import numpy
import pytest

import numers as np


def test_same_names_and_objects():
    assert set(numpy.__all__) <= set(dir(np))
    assert np.ndarray is numpy.ndarray and np.float64 is numpy.float64 and np.sin is numpy.sin
    assert np.__version__ == numpy.__version__
    assert np.mean is np.mean and np.mean.__name__ == "mean" and np.mean.__doc__ == numpy.mean.__doc__
    with pytest.raises(AttributeError):
        np.no_such_function


def test_submodules():
    import numers.linalg
    import numers.random as npr
    from numers.lib.stride_tricks import sliding_window_view
    from numers.linalg import norm
    from numers.typing import NDArray

    assert numers.linalg is np.linalg and npr is np.random and norm is np.linalg.norm
    assert type(sliding_window_view(np.arange(4), 2)) is np.Array
    assert type(npr.rand(3)) is np.Array
    assert NDArray is numpy.typing.NDArray
    with pytest.raises(ImportError):
        import numers.no_such_module


def test_star_import():
    names = {}
    exec("from numers import *", names)
    assert type(names["zeros"](3)) is np.Array


# Not NumPy's algorithm, so the last bits may differ, as the README says.
LAST_BIT = {"np.fft.fft(a)"}


@pytest.mark.parametrize("expr", [
    "a[0]", "a[1:]", "m[0]", "m[:, 1]", "a[a > 1]", "a.sum()", "m.sum(0)", "a.mean()", "a.max()", "a.argmax()", "a.std()",
    "a.prod()", "a.dot(a)", "a @ a", "m @ a", "a * 2", "a - 1", "a / 0", "-a", "a > 1", "a.T", "m.T", "a.astype(int)", "a.copy()",
    "np.sum(a)", "np.mean(m, axis=0)", "np.median(a)", "np.sqrt(a)", "np.sqrt(a[0])", "np.add.reduce(a)", "np.linalg.norm(a)",
    "np.linalg.det(m)", "np.linalg.inv(m).round(12)", "np.linalg.svd(m)[1].round(12)", "abs(np.linalg.eigh(m)[1]).round(12)", "np.unique(a, return_counts=True)",
    "np.split(a, 3)", "np.meshgrid(a, a)", "np.where(a > 1)", "np.where(a > 1, a, 0)", "np.concatenate([a, a])",
    "np.fft.fft(a)", "np.einsum('i,i->', a, a)", "np.interp(1.5, a, a)", "np.percentile(a, 50)", "np.cumsum(a)",
    "np.array(5)", "np.array([1, 'x', None], dtype=object)", "np.histogram(a)", "np.gradient(a)", "np.clip(a, 0, 1)",
    "a + a", "a + 1", "a + a[0]", "a[0] + a", "a.reshape(3, 1) + a", "np.r_[a, 1]", "np.ma.array(a).mean()", "np.trace(m)",
    "np.polyfit(a, a, 1)", "np.isclose(a, a)", "np.allclose(a, a)", "np.array_equal(a, a)", "np.linspace(0, 1, 3)",
    "[x for x in a]", "a.tolist()", "float(a[0])", "np.var(a)", "np.dot(a, 2)", "np.cross(a, a)", "repr(m)", "str(m)", "a.flags.owndata",
    "np.zeros(3).flags.owndata", "(a + a).flags.owndata", "np.ones((2, 3)).strides", "a.item(0)", "a.tobytes()", "a.nonzero()",
])
def test_expressions(expr):
    """Same values and types as NumPy, where `Array` stands for `ndarray`."""
    def run(mod):
        with numpy.errstate(all="ignore"):
            return eval(expr, {"np": mod, "a": mod.array([0.0, 1.0, 2.0]), "m": mod.array([[2.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 4.0]])})

    def same(got, want):
        if expr in LAST_BIT:
            numpy.testing.assert_allclose(got, want, rtol=1e-14, atol=1e-15)
            return
        if type(want) is numpy.ndarray:
            assert isinstance(got, numpy.ndarray) and got.dtype == want.dtype
        else:
            assert type(got) is type(want)
        if isinstance(want, (list, tuple)):
            assert len(got) == len(want)
            for g, w in zip(got, want):
                same(g, w)
        else:
            numpy.testing.assert_equal(got, want)

    same(run(np), run(numpy))


def test_identity():
    a, out = np.arange(3.0), np.empty(3)
    plain = numpy.empty(3)
    assert np.asarray(a) is a and np.asanyarray(a) is a and np.array(a, copy=False) is a
    assert np.array(a) is not a and not np.shares_memory(np.array(a), a)
    assert np.add(a, a, out=out) is out and np.cumsum(a, out=plain) is plain and type(plain) is numpy.ndarray
    shared = np.asarray(plain)
    assert type(shared) is np.Array and np.shares_memory(shared, plain)
    b = a
    b += 1
    assert b is a
    view = a[1:]
    view[0] = 7
    assert a[1] == 7


def test_owns_memory():
    a = np.zeros(3)
    a.resize(5, refcheck=False)
    assert a.shape == (5,)
    b = a + a
    b.resize(7, refcheck=False)
    assert b.shape == (7,)


def test_types_are_not_leaked():
    before = sys.getrefcount(np.Array)
    for _ in range(10_000):
        np.zeros(3) + np.zeros(3)
        np.zeros(3) + 1j
    assert abs(sys.getrefcount(np.Array) - before) < 100


def test_zero_dimensional():
    """NumPy's own functions pass out=... for these, which __array_ufunc__ never sees."""
    for make in (lambda n: n.array(3.0), lambda n: n.array(3), lambda n: n.asarray(numpy.array(3.0)),
                 lambda n: n.ones(3)[0, ...]):
        for name in ("std", "var", "nanstd", "nanvar", "mean", "median", "ptp", "sin"):
            got, want = getattr(np, name)(make(np)), getattr(numpy, name)(make(numpy))
            assert type(got) is type(want) and got == want
        assert np.quantile(np.arange(5.0), make(np) / 10) == numpy.quantile(numpy.arange(5.0), make(numpy) / 10)
        assert make(np).std() == 0 and np.vectorize(lambda x: x + 1)(make(np)) == make(numpy) + 1
        assert type(make(np) + np.ones(2)) is np.Array


def test_errstate():
    big = np.array([1e308, 1.0])
    with pytest.warns(RuntimeWarning, match="overflow encountered in add"):
        assert np.isinf((big + big)[0])
    with np.errstate(over="raise"), pytest.raises(FloatingPointError):
        big + big
    with np.errstate(over="ignore"):
        big + big


def test_pickle_copy_repr():
    a = np.arange(3.0)
    for b in (pickle.loads(pickle.dumps(a)), copy.copy(a), copy.deepcopy(a)):
        assert type(b) is np.Array and (b == a).all()
    assert repr(np.arange(3)) == "array([0, 1, 2])"
    for f in (np.mean, np.linalg.norm, np.random.rand, np.zeros):
        assert pickle.loads(pickle.dumps(f)) is f


def test_pickle_without_copying():
    a = np.arange(1000.0)
    buffers = []
    data = pickle.dumps(a, protocol=5, buffer_callback=buffers.append)
    b = pickle.loads(data, buffers=buffers)
    assert len(data) < 500 and type(b) is np.Array and np.shares_memory(a, b)


def test_signatures():
    for name in ("mean", "asarray", "zeros_like"):
        assert inspect.signature(getattr(np, name)) == inspect.signature(getattr(numpy, name))


def test_not_hashable():
    with pytest.raises(TypeError):
        hash(np.zeros(3))


def test_plain_subclass_decides_the_type():
    class Mine(numpy.ndarray):
        pass

    a, m = np.arange(3.0), numpy.arange(3.0).view(Mine)
    for r in (a + m, m + a, a * m, a == m, np.add(a, m), np.add(m, a), np.apply_along_axis(lambda x: x.view(Mine), 0, a)):
        assert type(r) is Mine


def test_classes_with_their_own_ufuncs():
    class Wrapped:
        """Like pandas or xarray: not an array, but ufuncs work."""

        def __init__(self, data):
            self.data = data

        def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
            assert ufunc is np.add  # numers.add is the very same object
            return Wrapped(getattr(ufunc, method)(*(getattr(x, "data", x) if type(x) is Wrapped else x for x in inputs), **kwargs))

    class Sub(numpy.ndarray):
        def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
            inputs = [x.view(numpy.ndarray) if type(x) is Sub else x for x in inputs]
            result = super().__array_ufunc__(ufunc, method, *inputs, **kwargs)
            return result if result is NotImplemented else result.view(Sub)

    a = np.arange(3.0)
    for r in (np.add(a, Wrapped(a)), np.add(Wrapped(a), a)):
        assert type(r) is Wrapped and r.data.tolist() == [0, 2, 4]
    s = numpy.arange(3.0).view(Sub)
    for r in (a + s, s + a, np.add(a, s), np.add(s, a)):
        assert type(r) is Sub and r.tolist() == [0, 2, 4]
    assert isinstance(np.sqrt, np.ufunc) and np.sqrt is numpy.sqrt


def test_functions_as_methods():
    class Thing:
        total = np.sum
        shape = (2,)

        def __array__(self, dtype=None, copy=None):
            return numpy.ones(2)

    assert Thing().total() == 2.0


def test_masked_arrays_and_subclasses_win():
    a = np.arange(3.0)
    m = numpy.ma.array([1.0, 2.0, 3.0], mask=[0, 1, 0])
    assert type(a + m) is numpy.ma.MaskedArray and type(m + a) is numpy.ma.MaskedArray
    assert type(numpy.matrix([1.0, 2.0, 3.0]) + a) is numpy.matrix

    class Other:
        __array_ufunc__ = None

        def __radd__(self, other):
            return "mine"

    assert a + Other() == "mine"


def test_pandas():
    pd = pytest.importorskip("pandas")
    a = np.arange(3.0)
    df = pd.DataFrame({"x": a, "y": a + 1})
    assert isinstance(df.x.values, np.ndarray)
    assert type(a + df.x) is pd.Series and type(df.x + a) is pd.Series
    assert df.x.sum() == 3.0 and np.sum(df.y.values) == 6.0
    assert df.groupby("x").y.agg(np.mean).tolist() == [1.0, 2.0, 3.0]


def test_scipy():
    pytest.importorskip("scipy")
    from scipy import linalg, optimize, signal, sparse, stats

    a = np.array([[4.0, 1.0], [1.0, 3.0]])
    assert np.allclose(linalg.inv(a) @ a, np.eye(2))
    assert np.allclose(sparse.csr_matrix(a) @ np.ones(2), [5.0, 4.0])
    assert optimize.minimize(lambda x: np.sum((x + 1) ** 2), np.zeros(2)).success
    assert stats.norm.cdf(np.zeros(2)).tolist() == [0.5, 0.5]
    assert signal.convolve(np.ones(3), np.ones(2)).tolist() == [1, 2, 2, 1]


def test_sklearn():
    pytest.importorskip("sklearn")
    from sklearn.linear_model import LinearRegression

    x = np.arange(10.0).reshape(-1, 1)
    assert np.allclose(LinearRegression().fit(x, x[:, 0] + 1).predict(x), x[:, 0] + 1)


def test_matplotlib():
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    (line,) = plt.plot(np.arange(3), np.arange(3) + 1)
    assert list(line.get_ydata()) == [1, 2, 3]
    plt.close()


def test_works_after_fork_and_spawn():
    # The parent's threads are busy before the fork; a child has none of them and works alone.
    code = ("import numers as np, multiprocessing as mp\n"
            "big = np.arange(1 << 20) * 0.5\n"
            "def work(n): return float(np.sum(np.tanh(big[:n] + 1)))\n"
            "if __name__ == '__main__':\n"
            "  want = [work(1 << 20), work(1 << 19)]\n"
            "  for how in {'fork', 'spawn'} & set(mp.get_all_start_methods()):\n"
            "    with mp.get_context(how).Pool(2) as p: print(p.map(work, [1 << 20, 1 << 19]) == want)")
    import pathlib, tempfile
    with tempfile.TemporaryDirectory() as d:
        path = pathlib.Path(d, "main.py")
        path.write_text(code)
        out = subprocess.run([sys.executable, str(path)], capture_output=True, text=True, timeout=60)
    assert out.stdout.count("True") == len({"fork", "spawn"} & set(mp.get_all_start_methods())), out.stdout + out.stderr
