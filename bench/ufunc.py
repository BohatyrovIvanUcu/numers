"""One ufunc, numers against NumPy: speed, and values and warnings for special inputs.

    python bench/ufunc.py log            inputs for the timing in [0.001, 100)
    python bench/ufunc.py tanh -10 10    inputs in [-10, 10)
"""
import sys, time, warnings

import numpy

import numers

name, low, high = sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 1e-3, float(sys.argv[3]) if len(sys.argv) > 3 else 100
f = getattr(numpy, name)


def best(*a):
    f(*a)
    times = []
    for _ in range(7):
        start = time.perf_counter()
        f(*a)
        times.append(time.perf_counter() - start)
    return min(times)


def ours(a):
    return numers.asarray(a) if getattr(numers, "_NATIVE", False) else a.view(numers.Array)


rng = numpy.random.default_rng(0)
with numpy.errstate(all="ignore"):
    for dt in "df":
        for n in [1000, 100_000, 5_000_000]:
            a = rng.uniform(low, high, n).astype(dt)
            t1, t2 = best(a), best(ours(a))
            print(dt, n, "numpy %.1f us  numers %.1f us  numpy / numers %.2f" % (t1 * 1e6, t2 * 1e6, t1 / t2))
    a = rng.uniform(0.5, 1.5, 5_000_000)
    a[123] = 0
    print("5M with one zero: numpy %.0f us  numers %.0f us" % (best(a) * 1e6, best(ours(a)) * 1e6))

# Each special value inside arrays of a few lengths, so that it lands in vector loops and in their tails.
specials = [0.0, -0.0, -1.0, 1.0, numpy.inf, -numpy.inf, numpy.nan, -numpy.nan, 5e-324, 1e-310, 1e-40, 3e38, 1e308, 1.7e308, 710.0, -746.0]


def ulps(a, b):
    """How far apart in units in the last place; NaN and NaN are equal."""
    a, b = numpy.asarray(a), numpy.asarray(b)
    i = {"d": numpy.int64, "f": numpy.int32}[a.dtype.char]
    key = lambda x: numpy.where(x.view(i) < 0, numpy.iinfo(i).min - x.view(i), x.view(i)).astype(numpy.int64)
    same = (a == b) | (numpy.isnan(a) & numpy.isnan(b))
    return numpy.where(same, 0, abs(key(a) - key(b))).max()


warned, worst = 0, 0
for dt in "df":
    for x in specials:
        for n in (1, 5, 17, 1000):
            with numpy.errstate(all="ignore"):
                a = numpy.full(n, 2.0, dt)
                a[n // 2] = x
            out = []
            for lib in (numpy, numers):
                with warnings.catch_warnings(record=True) as w, numpy.errstate(all="warn"):
                    warnings.simplefilter("always")
                    r = f(ours(a) if lib is numers else a)
                out.append((numpy.asarray(r), sorted(str(m.message) for m in w)))
            if out[0][1] != out[1][1]:
                warned += 1
                print("WARNINGS DIFFER", dt, x, n, "numpy", out[0][1], "numers", out[1][1])
            worst = max(worst, ulps(out[0][0], out[1][0]))
print("special inputs with other warnings:", warned, " largest difference:", worst, "ULP")
