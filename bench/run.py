"""rumpy against NumPy. Times are the best of 7 runs; a ratio above 1 means rumpy is faster.

    python bench/run.py
"""

import pathlib
import platform
import sys
import time

import numpy

import rumpy

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "tests"))
from functions import PORTED

SIZES = [3, 1_000, 100_000, 1_000_000, 10_000_000]


def best(f, *args):
    """Seconds per call."""
    f(*args)
    start = time.perf_counter()
    f(*args)
    n = max(1, int(0.01 / max(time.perf_counter() - start, 1e-7)))
    runs = []
    for _ in range(7):
        start = time.perf_counter()
        for _ in range(n):
            f(*args)
        runs.append((time.perf_counter() - start) / n)
    return min(runs)


def show(label, numpy_time, rumpy_time):
    unit, scale = ("ns", 1e9) if numpy_time < 1e-5 else ("us", 1e6) if numpy_time < 1e-2 else ("ms", 1e3)
    flag = "   <- slower" if rumpy_time > numpy_time * 1.1 else ""
    print(f"{label:34}{numpy_time * scale:10.1f}{rumpy_time * scale:10.1f} {unit}{numpy_time / rumpy_time:8.2f}x{flag}")


def cpu():
    try:
        return next(line.split(": ")[1].strip() for line in open("/proc/cpuinfo") if line.startswith("model name"))
    except (OSError, StopIteration):
        return platform.processor()


def main():
    blas = numpy.show_config("dicts")["Build Dependencies"]["blas"]
    print(f"{cpu()}, Python {platform.python_version()}, NumPy {numpy.__version__}, {blas['name']} {blas['version']}\n")
    print(f"{'ported':34}{'NumPy':>10}{'rumpy':>10}")
    rng = numpy.random.default_rng(0)
    for name, (f, count, _) in PORTED.items():
        for dtype in ("d", "f", "l"):
            for size in SIZES:
                args = [(rng.random(size) * 100).astype(dtype) for _ in range(count)]
                show(f"{name} {numpy.dtype(dtype)} {size:,}", best(f, *args), best(f, *(a.view(rumpy.Array) for a in args)))

    print(f"\n{'not ported: cost of the detour':34}{'NumPy':>10}{'rumpy':>10}")
    detour = {
        "a * a": lambda np, a: a * a,
        "np.sqrt(a)": lambda np, a: np.sqrt(a),
        "a.sum()": lambda np, a: a.sum(),
        "np.sum(a)": lambda np, a: np.sum(a),
        "np.zeros(3)": lambda np, a: np.zeros(3),
        "np.array([1, 2, 3])": lambda np, a: np.array([1, 2, 3]),
        "a[0]": lambda np, a: a[0],
        "a[1:]": lambda np, a: a[1:],
        "np.linalg.norm(a)": lambda np, a: np.linalg.norm(a),
        "np.concatenate((a, a))": lambda np, a: np.concatenate((a, a)),
    }
    for label, f in detour.items():
        show(f"{label}, 3 elements", best(f, numpy, numpy.ones(3)), best(f, rumpy, rumpy.ones(3)))


if __name__ == "__main__":
    main()
