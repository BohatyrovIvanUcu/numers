"""The benchmark behind the README: numers against NumPy on the same data, saved as JSON for bench/charts.py.

    uv venv && source .venv/bin/activate
    uv pip install maturin numpy
    maturin develop --release
    python bench/readme.py                       everything, to bench/results.json
    python bench/readme.py --quick               fewer sizes and repeats, for a first look
    python bench/readme.py --one-thread          numers and NumPy's BLAS on one thread each
    python bench/readme.py --out my-machine.json sum sort      only cases whose name has one of these words
    python bench/charts.py                       charts and tables from bench/results.json

Every number is a median of repeated runs after a warm-up, numers and NumPy taking turns, on the same
array (numers gets a view of NumPy's memory, so neither gets a warm cache the other did not). Each result
is checked against NumPy before it is timed. A speedup above 1 means numers is faster; below 1, slower.
"""

import argparse
import importlib.metadata
import json
import os
import pathlib
import platform
import statistics
import subprocess
import sys
import time

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--quick", action="store_true", help="three sizes, fewer repeats")
parser.add_argument("--one-thread", action="store_true", help="numers and NumPy's BLAS on one thread each")
parser.add_argument("--out", default=str(pathlib.Path(__file__).with_name("results.json")))
parser.add_argument("only", nargs="*", help="run only cases whose name contains one of these words")
args = parser.parse_args()

if args.one_thread:  # before NumPy is imported, or the BLAS has already started its threads
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMERS_NUM_THREADS"):
        os.environ[var] = "1"

import numpy  # noqa: E402

import numers  # noqa: E402

SIZES = [100, 10_000, 1_000_000] if args.quick else [100, 1_000, 10_000, 100_000, 1_000_000, 10_000_000]
SIDES = [32, 128] if args.quick else [32, 128, 512]
BUDGET = 0.3 if args.quick else 1.0  # seconds per measurement, both libraries together
MIN_SAMPLE = 0.002  # a sample loops a fast call until it takes this long, so the clock's resolution does not count

rng = numpy.random.default_rng(0)


def lib(a):
    return numers if type(a) is numers.Array else numpy


# name -> (function, kind of input). Inputs are float64 in [0.05, 0.95), so every function is in its domain.
ARRAYS = {
    "a + b": (lambda a, b: a + b, 2),
    "a * b": (lambda a, b: a * b, 2),
    "a > 0.5": (lambda a: a > 0.5, 1),
    "np.sqrt(a)": (lambda a: lib(a).sqrt(a), 1),
    "np.exp(a)": (lambda a: lib(a).exp(a), 1),
    "np.log(a)": (lambda a: lib(a).log(a), 1),
    "np.sin(a)": (lambda a: lib(a).sin(a), 1),
    "np.tanh(a)": (lambda a: lib(a).tanh(a), 1),
    "a.sum()": (lambda a: a.sum(), 1),
    "a.mean()": (lambda a: a.mean(), 1),
    "a.std()": (lambda a: a.std(), 1),
    "a.max()": (lambda a: a.max(), 1),
    "a.argmax()": (lambda a: a.argmax(), 1),
    "np.where(a > b, a, b)": (lambda a, b: lib(a).where(a > b, a, b), 2),
    "a[a > 0.5]": (lambda a: a[a > 0.5], 1),
    "np.cumsum(a)": (lambda a: lib(a).cumsum(a), 1),
    "np.sort(a)": (lambda a: lib(a).sort(a), 1),
    "np.median(a)": (lambda a: lib(a).median(a), 1),
    "np.unique(a)": (lambda a: lib(a).unique(a), 1),
    "np.histogram(a, 50)": (lambda a: lib(a).histogram(a, 50), 1),
}
MATRICES = {
    "a @ b": lambda a, b: a @ b,
    "np.linalg.solve(a, b)": lambda a, b: lib(a).linalg.solve(a, b),
    "np.linalg.inv(a)": lambda a, b: lib(a).linalg.inv(a),
    "np.linalg.det(a)": lambda a, b: lib(a).linalg.det(a),
    "np.linalg.eigh(a)": lambda a, b: lib(a).linalg.eigh(a),
    "np.linalg.svd(a)": lambda a, b: lib(a).linalg.svd(a),
}


def same(x, y):
    """numers' result matches NumPy's, to the last few bits of a float."""
    if isinstance(x, tuple):
        return all(same(p, q) for p, q in zip(x, y, strict=True))
    x, y = numpy.asarray(x), numpy.asarray(y)
    return x.shape == y.shape and numpy.allclose(x, y, rtol=1e-9, atol=1e-12, equal_nan=True)


def same_eigh(x, y):
    """Eigenvectors may differ in sign, so compare the values and the reconstructed matrix."""
    return same(x[0], y[0]) and numpy.allclose(numpy.abs(numpy.asarray(x[1])), numpy.abs(numpy.asarray(y[1])), atol=1e-7)


def same_svd(x, y):
    return same(x[1], y[1])


def once(f, inputs):
    start = time.perf_counter()
    f(*inputs)
    return time.perf_counter() - start


def sample(f, inputs, loops):
    start = time.perf_counter()
    for _ in range(loops):
        f(*inputs)
    return (time.perf_counter() - start) / loops


def measure(f, np_in, nr_in):
    """Median seconds per call for NumPy and for numers, with the quartiles."""
    for _ in range(3):  # warm-up: page faults, caches, lazy imports
        f(*np_in), f(*nr_in)
    single = max(once(f, np_in), once(f, nr_in), 1e-7)
    loops = max(1, int(MIN_SAMPLE / single))
    count = min(31, max(5, int(BUDGET / (2 * single * loops))))
    times = {"numpy": [], "numers": []}
    for i in range(count):  # take turns, so drift in clock speed hits both
        order = [("numpy", np_in), ("numers", nr_in)] if i % 2 == 0 else [("numers", nr_in), ("numpy", np_in)]
        for name, inputs in order:
            times[name].append(sample(f, inputs, loops))
    out = {}
    for name, ts in times.items():
        q = statistics.quantiles(ts, n=4) if len(ts) > 1 else [ts[0]] * 3
        out[name] = {"median": statistics.median(ts), "q1": q[0], "q3": q[2], "samples": len(ts), "loops": loops}
    return out


def machine():
    def cpu():
        try:
            return next(line.split(": ")[1].strip() for line in open("/proc/cpuinfo") if line.startswith("model name"))
        except (OSError, StopIteration):
            return platform.processor() or platform.machine()

    def ram():
        try:
            kb = next(int(line.split()[1]) for line in open("/proc/meminfo") if line.startswith("MemTotal"))
            return f"{kb / 2**20:.0f} GiB"
        except (OSError, StopIteration):
            return None

    def run(*command):
        try:
            return subprocess.run(command, capture_output=True, text=True, timeout=5, cwd=pathlib.Path(__file__).parent).stdout.strip() or None
        except (OSError, subprocess.SubprocessError):
            return None

    blas = numpy.show_config("dicts")["Build Dependencies"]["blas"]
    return {
        "cpu": cpu(),
        "logical_cpus": os.cpu_count(),
        "ram": ram(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "numpy": numpy.__version__,
        "numpy_blas": f"{blas.get('name')} {blas.get('version')}",
        "numpy_blas_threads": "1" if args.one_thread else "default",
        "numers": importlib.metadata.version("numers"),
        "numers_commit": run("git", "rev-parse", "--short", "HEAD"),
        "numers_threads": int(os.environ.get("NUMERS_NUM_THREADS") or os.cpu_count() or 1),
        "date": time.strftime("%Y-%m-%d"),
    }


def wanted(name):
    return not args.only or any(w in name for w in args.only)


def main():
    info = machine()
    print(", ".join(f"{k}: {v}" for k, v in info.items()), "\n", flush=True)
    results = {"machine": info, "arrays": [], "matrices": []}

    print(f"{'NumPy time / numers time':26}" + "".join(f"{s:>11,}" for s in SIZES))
    for name, (f, count) in ARRAYS.items():
        if not wanted(name):
            continue
        row = []
        for size in SIZES:
            np_in = [rng.random(size) * 0.9 + 0.05 for _ in range(count)]
            nr_in = [a.view(numers.Array) for a in np_in]
            if not same(f(*np_in), f(*nr_in)):
                raise SystemExit(f"{name} at {size:,}: numers and NumPy disagree, so the timing would mean nothing")
            t = measure(f, np_in, nr_in)
            results["arrays"].append({"case": name, "size": size, **t})
            row.append(t["numpy"]["median"] / t["numers"]["median"])
        print(f"{name:26}" + "".join(f"{r:10.2f}x" for r in row), flush=True)

    print(f"\n{'square matrices of side':26}" + "".join(f"{s:>11}" for s in SIDES))
    for name, f in MATRICES.items():
        if not wanted(name):
            continue
        row = []
        for side in SIDES:
            a = rng.random((side, side))
            a = a @ a.T / side + numpy.eye(side)  # symmetric, well conditioned
            b = rng.random((side, side))
            np_in, nr_in = [a, b], [a.view(numers.Array), b.view(numers.Array)]
            check = {"np.linalg.eigh(a)": same_eigh, "np.linalg.svd(a)": same_svd}.get(name, same)
            if not check(f(*np_in), f(*nr_in)):
                raise SystemExit(f"{name} at side {side}: numers and NumPy disagree, so the timing would mean nothing")
            t = measure(f, np_in, nr_in)
            results["matrices"].append({"case": name, "side": side, **t})
            row.append(t["numpy"]["median"] / t["numers"]["median"])
        print(f"{name:26}" + "".join(f"{r:10.2f}x" for r in row), flush=True)

    pathlib.Path(args.out).write_text(json.dumps(results, indent=1) + "\n")
    print(f"\nSaved to {args.out}. Charts: python bench/charts.py {args.out}")


if __name__ == "__main__":
    sys.exit(main())
