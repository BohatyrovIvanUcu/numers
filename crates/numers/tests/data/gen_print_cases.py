"""Writes print_cases.txt: NumPy's repr and str of many arrays, for tests/print.rs.

Run with NumPy 2.x: python gen_print_cases.py. One case per line, tab-separated:
dtype, shape, layout (c, or t: the data is the transpose), options, data (hex bytes or
arange:N), repr, str. Backslash, newline and tab in the strings are escaped.
"""

import os

import numpy as np

rng = np.random.default_rng(20261216)
cases = []
INTS = ["int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64"]
FLOATS = ["float32", "float64"]
COMPLEX = ["complex64", "complex128"]
OPTION_SETS = [
    {"precision": 3},
    {"precision": 0},
    {"sign": "+"},
    {"sign": " "},
    {"suppress": True},
    {"floatmode": "fixed"},
    {"floatmode": "unique"},
    {"floatmode": "maxprec_equal"},
    {"floatmode": "fixed", "precision": 2},
    {"linewidth": 40},
    {"threshold": 10},
    {"threshold": 10, "edgeitems": 1},
    {"threshold": 5, "edgeitems": 2, "linewidth": 30},
    {"nanstr": "NaN", "infstr": "Inf"},
    {"nanstr": "missing", "infstr": "big", "sign": " "},
]


def add(a, opts=None, layout="c"):
    opts = opts or {}
    a = np.asarray(a)
    data = a.T if layout == "t" else a
    data = np.ascontiguousarray(data)
    with np.printoptions(**opts):
        r, s = repr(a), str(a)
    o = ";".join(f"{k}={'space' if v == ' ' else v}" for k, v in opts.items())
    cases.append((str(a.dtype), ",".join(map(str, a.shape)), layout, o, data.tobytes().hex(), r, s))


def add_arange(n, dtype, shape, opts=None):
    a = np.arange(n).astype(dtype).reshape(shape)
    with np.printoptions(**(opts or {})):
        r, s = repr(a), str(a)
    o = ";".join(f"{k}={v}" for k, v in (opts or {}).items())
    cases.append((dtype, ",".join(map(str, shape)), "c", o, f"arange:{n}", r, s))


def rand(dtype, shape):
    if dtype == "bool":
        return rng.random(shape) < 0.5
    if dtype in INTS:
        info = np.iinfo(dtype)
        if rng.random() < 0.5:
            return rng.integers(info.min, info.max, shape, dtype=dtype, endpoint=True)
        return rng.integers(max(info.min, -100), 100, shape).astype(dtype)
    if dtype in FLOATS:
        scale = 10.0 ** rng.integers(-6, 9)
        return (rng.standard_normal(shape) * scale).astype(dtype)
    re, im = rand(FLOATS[COMPLEX.index(dtype)], shape), rand(FLOATS[COMPLEX.index(dtype)], shape)
    return (re + 1j * im).astype(dtype)


SHAPES = [(), (0,), (1,), (5,), (2, 3), (2, 3, 4), (2, 0), (0, 3), (3, 1, 2), (2, 2, 2, 2)]
for dt in ["bool", *INTS, *FLOATS, *COMPLEX]:
    for sh in SHAPES:
        add(rand(dt, sh))

# Floats of every magnitude, the same and mixed.
for dt in FLOATS:
    for e in range(-40, 40, 3):
        with np.errstate(over="ignore"):
            add((10.0 ** rng.uniform(e, e + 1, 6) * rng.choice([-1, 1], 6)).astype(dt))
    for _ in range(25):
        add((10.0 ** rng.uniform(-12, 12, 5) * rng.choice([-1, 1], 5)).astype(dt))
    for _ in range(15):
        add((10.0 ** rng.uniform(-3, 7, 4)).astype(dt))
    bits = rng.integers(0, 2**63, 400, dtype=np.uint64)
    v = bits.view(np.float64) if dt == "float64" else bits.astype(np.uint32).view(np.float32)
    v = v[np.isfinite(v)]
    for k in range(20):
        add(v[4 * k:4 * k + 4])
    for x in [0.0, -0.0, 1.0, -1.5, 0.1, 1 / 3, 1e-5, 1e-4, 1e5, 1e6, 999999.0, 1e7, 1e8, 1e10,
              1e15, 1e16, 1e17, 1e-300, 5e-324, 1.7976931348623157e308, 3.4028235e38, 1e-45,
              np.nan, -np.nan, np.inf, -np.inf, 123456.789, 0.00012345]:
        with np.errstate(over="ignore"):
            add(np.array(x, dtype=dt))
    for row in [[0.0, -0.0, 1.0, np.nan, np.inf, -np.inf], [np.nan], [np.inf], [-np.inf, np.nan],
                [np.nan, 1.5, -2.25], [1e-5, 1.0], [1e8, 1.0], [1e7, 1.0], [1e6, 2.0],
                [999999.0, 1.0], [1e16], [1e-9, -1e-9, 1.0], [0.1 + 0.2, 1 / 3, 2 / 3],
                [k / 2**9 for k in range(1, 12)], [k / 2**10 for k in range(1, 12)],
                [k / 2**11 + 100 for k in range(1, 12)], [0.5, 1.5, 2.5], [1, 1000.0], [1, 1001.0],
                [0.99999999999, 1.000000001], [1e-4, 1.0], [1.0000001e-4, 0.1], [0.0, 0.0],
                [-0.0], [5e-324, 1.0], [1.7976931348623157e308, -1.0], [3.4028235e38, 1.0],
                [1e-45, 1.0], [12345678.9, 1.0], [-1e-10, 1.0]]:
        with np.errstate(over="ignore"):
            add(np.array(row, dtype=dt))

for dt in COMPLEX:
    fl = FLOATS[COMPLEX.index(dt)]
    for _ in range(15):
        re = 10.0 ** rng.uniform(-8, 8, 4) * rng.choice([-1, 1], 4)
        im = 10.0 ** rng.uniform(-8, 8, 4) * rng.choice([-1, 1], 4)
        add((re + 1j * im).astype(dt))
    for z in [1 + 2j, 2j, complex(-0.0, 2), complex(0.0, -0.0), complex(1, -2), complex(np.nan, 1),
              complex(1, np.inf), complex(np.inf, -np.inf), complex(-np.inf, np.nan),
              complex(0, np.nan), 1.5 + 0j, 1e20 + 1e-5j, complex(0, 1e20), 0.1 + 0.2j, 0j]:
        add(np.array(z, dtype=dt))
    add(np.array([1 + 2j, complex(np.nan, np.inf), complex(-np.inf, 0), 0.5j], dtype=dt))
    add(np.array([1e-10 + 1j, 3 - 1e9j], dtype=dt))
    add(np.array([[1 + 1j, 2.5 - 3j], [-0.0 - 0j, 1e3j]], dtype=dt))

# Values whose shortest digits tie between two candidates.
for _ in range(10):
    add(rng.integers(2**24, 2**31, 6).astype("float32"))
    add((rng.integers(10**5 * 8, 10**6 * 8, 6) / 8).astype("float32"))
    add(rng.integers(2**53, 2**62, 6).astype("float64"))
    add(rng.integers(0, 2**31, 8, dtype=np.uint32).view(np.float32))
# Powers of two: the interval of values that read back is narrower below them.
for k in [-96, -60, 87, 90, 100, 127]:
    add(np.array(2.0**k, dtype="float32"))
    add(np.array([2.0**k], dtype="float32"))
for k in range(-1074, 1024, 37):
    add(np.array(2.0**k))
    add(np.array([2.0**k]), {"floatmode": "unique"})
for x in [362924.625, 16777217.0, 2.0**60 + 2**8, 2.0**-149 * 3]:
    add(np.array(x, dtype="float32"))
    add(np.array([x, 1.0], dtype="float32"))

# Wrapping, transposes, summaries.
add(np.arange(30.0) * 1.1)
add(rng.standard_normal(40))
add(rng.standard_normal(40).astype("float32"))
add(rng.integers(-10**12, 10**12, (3, 30)))
add(rand("complex128", (20,)))
add(rand("complex64", (3, 9)))
add(rng.random(50) < 0.5)
add(rng.standard_normal((3, 4)), layout="t")
add(rng.integers(0, 100, (2, 3, 4)).astype("int16"), layout="t")
add(rand("complex128", (2, 5)), layout="t")
add_arange(2000, "int64", (2000,))
add_arange(2000, "float64", (2000,))
add_arange(1200, "int32", (30, 40))
add_arange(1500, "int64", (10, 10, 15))
add_arange(2000, "bool", (2000,))
add_arange(1001, "uint8", (1001,))
add_arange(5000, "float32", (5, 10, 100))
add_arange(1100, "complex128", (1100,))
add(rng.standard_normal((30, 40)))
add((10.0 ** rng.uniform(-8, 8, 1500)).astype("float32"))
add(rand("complex64", (1001,)))
with np.errstate(over="ignore"):
    big = np.concatenate([[np.nan, -np.inf], 10.0 ** rng.uniform(-3, 3, 1500), [np.inf]])
add(big)

# Non-default options.
bases = [
    np.array([1.5, -2.25, np.nan, np.inf, -0.0, 1e-9]),
    np.array([0.1, 1.0, 12345.678, -3.0]),
    np.array([1e-9, 1.0, 1000.5]),
    np.array([1.0, 2.0, 3.0]),
    np.array([np.nan, np.inf]),
    np.array([[1.5, 2.0], [3.25, -4.0]], dtype="float32"),
    np.array([1 + 2j, -3.5 - 1e-3j, complex(np.nan, np.inf)]),
    np.array([-5, 12, 300, 0]),
    np.array([5, 12, 300, 0], dtype="uint16"),
    np.array([True, False]),
    np.arange(24.0).reshape(2, 3, 4) / 3,
    np.arange(30) * 1000,
    np.array(2.5),
    np.array(-7),
    np.array(7, dtype="uint8"),
]
for opts in OPTION_SETS:
    for b in bases:
        add(b, opts)

add(np.frombuffer(bytes(range(97, 103)), dtype="V3"))
add(np.frombuffer(bytes([0, 1, 0x7F, 0xFF, 32, 10, 92, 39]), dtype="V2").reshape(2, 2))


def esc(s):
    return s.replace("\\", "\\\\").replace("\n", "\\n").replace("\t", "\\t")


out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "print_cases.txt")
with open(out, "w") as f:
    f.write(f"# numpy {np.__version__}\n")
    for c in cases:
        f.write("\t".join(c[:5] + (esc(c[5]), esc(c[6]))) + "\n")
print(len(cases), "cases")
