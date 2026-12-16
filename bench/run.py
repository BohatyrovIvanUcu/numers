"""numers against NumPy. Times are the best of 5 runs; a ratio above 1 means numers is faster.

    python bench/run.py               everything, or only names that contain a word:
    python bench/run.py sum mean
"""

import os
import pathlib
import platform
import sys
import time

import numpy

import numers

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "tests"))
from functions import PORTED, REDUCTIONS

SIZES = [3, 1_000, 100_000, 5_000_000]


def best(f, *args):
    """Seconds per call."""
    f(*args)
    start = time.perf_counter()
    f(*args)
    n = max(1, int(0.004 / max(time.perf_counter() - start, 1e-7)))
    runs = []
    for _ in range(5):
        start = time.perf_counter()
        for _ in range(n):
            f(*args)
        runs.append((time.perf_counter() - start) / n)
    return min(runs)


def show(label, numpy_time, numers_time):
    unit, scale = ("ns", 1e9) if numpy_time < 1e-5 else ("us", 1e6) if numpy_time < 1e-2 else ("ms", 1e3)
    flag = "   <- slower" if numers_time > numpy_time * 1.1 else ""
    print(f"{label:34}{numpy_time * scale:10.1f}{numers_time * scale:10.1f} {unit}{numpy_time / numers_time:8.2f}x{flag}")


def ours(a):
    return numers.asarray(a) if getattr(numers, "_NATIVE", False) else a.view(numers.Array)


def lib(a):
    return numers if type(a) is numers.Array else numpy


def cpu():
    try:
        return next(line.split(": ")[1].strip() for line in open("/proc/cpuinfo") if line.startswith("model name"))
    except (OSError, StopIteration):
        return platform.processor()


def main():
    blas = numpy.show_config("dicts")["Build Dependencies"]["blas"]
    print(f"{cpu()}, {os.cpu_count()} threads, Python {platform.python_version()}, NumPy {numpy.__version__}, {blas['name']} {blas['version']}\n")
    print(f"{'ported: NumPy time / numers time':34}" + "".join(f"{size:>12,}" for size in SIZES))
    rng = numpy.random.default_rng(0)
    slow = total = 0
    cases = [*PORTED.items()]
    for name in REDUCTIONS:
        cases.append((f"a.{name}()", (lambda a, m=name: getattr(a, m)(), 1, "dfl", 0)))
        cases.append((f"a.{name}(axis=0)", (lambda a, m=name: getattr(a, m)(axis=0), 2, "dfl", 0)))
        cases.append((f"a.{name}(axis=1)", (lambda a, m=name: getattr(a, m)(axis=1), 2, "dfl", 0)))
    cases.append(("np.sum(a)", (lambda a: numpy.sum(a), 1, "dfl", 0)))
    cases.append(("np.where(c, a, b)", (lambda c, a, b: lib(a).where(c, a, b), 3, "dfl", 0)))
    cases.append(("np.clip(a, 0.2, 0.7)", (lambda a: numpy.clip(a, 0.2, 0.7), 1, "df", 0)))
    cases.append(("np.clip(a, 2, 5)", (lambda a: numpy.clip(a, 2, 5), 1, "l", 0)))
    cases.append(("a.clip(0.2, 0.7)", (lambda a: a.clip(0.2, 0.7), 1, "df", 0)))
    for name, f, count in [
        ("a @ b", lambda a, b: a @ b, 2),
        ("a @ v", lambda a, b: a @ b[0], 2),
        ("np.dot(v, v)", lambda a: lib(a).dot(a, a), 1),
        ("np.linalg.norm(v)", lambda a: lib(a).linalg.norm(a), 1),
    ]:
        cases.append((name, (f, count, "dfl" if "@" not in name else "df", 0)))
    cases.append(("np.cross(a, b)", (lambda a, b: lib(a).cross(a, b), 2, "dfl", 0)))
    cases.append(("stack of 4x4 @", (lambda a: a @ a, 1, "dfl", 0)))
    for name, f in [
        ("np.sort(a)", lambda a: lib(a).sort(a)),
        ("np.argsort(a)", lambda a: lib(a).argsort(a)),
        ("np.sort(a, axis=0)", lambda a: lib(a).sort(a, axis=0)),
        ("np.partition(a, k)", lambda a: lib(a).partition(a, len(a) // 2)),
        ("np.median(a)", lambda a: lib(a).median(a)),
        ("np.percentile(a, 90)", lambda a: lib(a).percentile(a, 90)),
        ("np.cumsum(a)", lambda a: lib(a).cumsum(a)),
        ("np.searchsorted(s, a)", lambda a: lib(a).searchsorted(a[:: max(1, len(a) // 1000)], a)),
        ("np.unique(a)", lambda a: lib(a).unique(a)),
        ("np.unique(a, counts)", lambda a: lib(a).unique(a, return_counts=True)),
        ("np.histogram(a, 50)", lambda a: lib(a).histogram(a, 50)),
        ("np.bincount(i)", lambda a: lib(a).bincount((a * 100).astype(int))),
        ("a[a > 0.5]", lambda a: a[a > 0.5]),
        ("a[i]", lambda a: a[(a * len(a)).astype(int) % len(a)]),
        ("a[m] = 0", lambda a: a.copy().__setitem__(a > 0.5, 0)),
        ("np.nonzero(a > 0.5)", lambda a: lib(a).nonzero(a > 0.5)),
    ]:
        cases.append((name, (f, 1, "dfl" if "bincount" not in name else "d", 0)))
    wanted = sys.argv[1:]
    for name, (f, count, dtypes, _) in cases:
        if wanted and not any(w in name for w in wanted):
            continue
        if name.startswith("ndarray.") and name not in ("ndarray.__add__", "ndarray.__lt__", "ndarray.__pow__"):
            continue  # the same loops as the ufuncs
        for dtype in "dfl":
            if dtype not in dtypes:
                continue
            row = []
            for size in SIZES:
                # Within the domain of every function; 1 to 6 for integers.
                values = [rng.random(size) * 0.9 + 0.05 if dtype in "df" else rng.integers(1, 7, size) for _ in range(count)]
                args = [v.astype(dtype) for v in values]
                if "axis" in name or name.startswith("a @"):  # square matrices
                    side = max(2, int(size**0.5))
                    args = [numpy.resize(a, (side, side)) for a in args]
                if "cross" in name:
                    args = [numpy.resize(a, (max(1, size // 3), 3)) for a in args]
                if "stack" in name:
                    args = [numpy.resize(args[0], (max(1, size // 16), 4, 4))]
                if "where" in name:
                    args[0] = args[1] > args[2]
                if name == "arccosh":
                    args = [a + 1 for a in args]
                with numpy.errstate(all="ignore"):
                    row.append(best(f, *args) / best(f, *(ours(a) for a in args)))
            total += len(row)
            slow += sum(r < 0.9 for r in row)
            print(f"{name:26}{numpy.dtype(dtype)!s:8}" + "".join(f"{r:11.2f}{'x' if r >= 0.9 else '!'}" for r in row), flush=True)
    print(f"\n{slow} of {total} are more than 10% slower than NumPy, marked with !")

    sides = [4, 30, 300]
    print(f"\n{'linalg, square matrices of side':34}" + "".join(f"{s:>12}" for s in sides))
    linalg = {
        "solve(a, b)": lambda np, a: np.linalg.solve(a, a[0]),
        "inv(a)": lambda np, a: np.linalg.inv(a),
        "det(a)": lambda np, a: np.linalg.det(a),
        "cholesky(a @ a.T)": lambda np, a: np.linalg.cholesky(a),
        "eigh(a)": lambda np, a: np.linalg.eigh(a),
        "eigvalsh(a)": lambda np, a: np.linalg.eigvalsh(a),
        "svd(a)": lambda np, a: np.linalg.svd(a),
        "svd(a, compute_uv=False)": lambda np, a: np.linalg.svd(a, compute_uv=False),
    }
    for label, f in linalg.items():
        if wanted and not any(w in label for w in wanted):
            continue
        row = []
        for side in sides:
            a = rng.random((side, side))
            a = a @ a.T / side + numpy.eye(side)  # the determinant fits in float64
            row.append(best(f, numpy, a) / best(f, numers, ours(a)))
        print(f"{label:34}" + "".join(f"{r:11.2f}{'x' if r >= 0.9 else '!'}" for r in row), flush=True)

    print(f"\n{'not ported: cost of the detour':34}{'NumPy':>10}{'numers':>10}")
    detour = {
        "np.divmod(a, 2)": lambda np, a: np.divmod(a, 2),
        "np.zeros(3)": lambda np, a: np.zeros(3),
        "np.array([1, 2, 3])": lambda np, a: np.array([1, 2, 3]),
        "a[0]": lambda np, a: a[0],
        "a[1:]": lambda np, a: a[1:],
        "np.concatenate((a, a))": lambda np, a: np.concatenate((a, a)),
    }
    for label, f in detour.items():
        show(f"{label}, 3 elements", best(f, numpy, numpy.ones(3)), best(f, numers, numers.ones(3)))


if __name__ == "__main__":
    main()
