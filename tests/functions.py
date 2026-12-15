"""What is ported to Rust. The tests and the benchmark both read this table."""

import operator
from typing import Callable, NamedTuple

import numpy

BOOL, SIGNED, UNSIGNED, FLOATS = "?", "bhilq", "BHILQ", "fd"
INTS = SIGNED + UNSIGNED
NUMBERS = BOOL + INTS + FLOATS
WIDE = "hilqHILQfd"  # NumPy computes sqrt(int8) in float16, which is not ported


class Ported(NamedTuple):
    function: Callable
    inputs: int
    dtypes: str  # run in Rust, at least if all inputs have the same one
    ulp: int = 0  # allowed difference from NumPy, in units of the last place


PORTED = {}


def _add(names, inputs, dtypes, ulp=0):
    for name in names.split():
        PORTED[name] = Ported(getattr(numpy, name), inputs, dtypes, ulp)


_add("add multiply maximum minimum fmax fmin equal not_equal less less_equal greater greater_equal", 2, NUMBERS)
_add("logical_and logical_or logical_xor", 2, NUMBERS)
_add("subtract floor_divide remainder fmod", 2, INTS + FLOATS)
_add("power", 2, INTS + FLOATS, 4)
_add("float_power", 2, NUMBERS, 4)
_add("bitwise_and bitwise_or bitwise_xor", 2, BOOL + INTS)
_add("left_shift right_shift gcd lcm", 2, INTS)
_add("bitwise_count", 1, INTS)
_add("divide", 2, NUMBERS)
_add("copysign heaviside", 2, WIDE)
_add("nextafter", 2, WIDE)
_add("arctan2 hypot logaddexp logaddexp2", 2, WIDE, 4)
_add("logical_not", 1, NUMBERS)
_add("absolute negative positive sign square", 1, INTS + FLOATS)
_add("invert", 1, BOOL + INTS)
_add("sqrt fabs signbit spacing", 1, WIDE)
_add("cbrt exp exp2 expm1 log log2 log10 log1p sin cos tan arcsin arccos arctan sinh cosh tanh arcsinh arccosh arctanh "
     "deg2rad radians rad2deg degrees", 1, WIDE, 4)
_add("reciprocal floor ceil trunc rint isnan isinf isfinite", 1, FLOATS)

# operator -> the ufunc whose Rust loop it runs
OPERATORS = {
    "add": "add", "sub": "subtract", "mul": "multiply", "truediv": "divide", "floordiv": "floor_divide", "mod": "remainder",
    "pow": "power", "and_": "bitwise_and", "or_": "bitwise_or", "xor": "bitwise_xor", "lshift": "left_shift",
    "rshift": "right_shift", "eq": "equal", "ne": "not_equal", "lt": "less", "le": "less_equal", "gt": "greater",
    "ge": "greater_equal", "neg": "negative", "pos": "positive", "abs": "absolute", "invert": "invert",
}
INPLACE = ["iadd", "isub", "imul", "itruediv", "ifloordiv", "imod", "ipow", "iand", "ior", "ixor", "ilshift", "irshift"]
for _op, _ufunc in OPERATORS.items():
    PORTED[f"ndarray.__{_op.strip('_')}__"] = PORTED[_ufunc]._replace(function=getattr(operator, _op))

# Methods of arrays and, with the same name, functions: what they reduce in Rust, with any axis and keepdims.
REDUCTIONS = dict.fromkeys("sum prod max min mean var std any all argmax argmin".split(), NUMBERS)

# Functions, and methods of the same name, that run in Rust for the common arguments.
LINALG = "solve inv det slogdet cholesky eigh eigvalsh svd svdvals qr lstsq pinv matrix_rank".split()
SORTING = ("sort argsort partition argpartition cumsum cumprod searchsorted median percentile quantile unique take nonzero "
           "flatnonzero count_nonzero bincount histogram").split()

# Never ported. NumPy keeps serving these in Python.
LEGACY = {
    "char", "strings", "ma", "rec", "matrix", "bmat", "asmatrix", "recarray", "record", "memmap",
    "datetime_as_string", "datetime_data", "busday_count", "busday_offset", "is_busday",
    "busdaycalendar", "isnat",
    "fix",
    "poly", "polyadd", "polyder", "polydiv", "polyfit", "polyint", "polymul", "polysub", "polyval", "roots",
    "test", "info", "show_config", "show_runtime", "get_include",
    "array2string", "array_repr", "array_str", "format_float_positional", "format_float_scientific",
    "base_repr", "binary_repr",
    "printoptions", "get_printoptions", "set_printoptions",
    "save", "savez", "savez_compressed", "load", "loadtxt", "savetxt", "genfromtxt", "fromregex",
    "frompyfunc", "apply_along_axis", "apply_over_axes", "fromiter", "fromfunction",
    "frombuffer", "fromfile", "fromstring", "from_dlpack",
    "seterr", "geterr", "seterrcall", "geterrcall", "setbufsize", "getbufsize",
    "can_cast", "result_type", "promote_types", "min_scalar_type", "common_type",
    "isdtype", "issubdtype", "typename", "mintypecode", "isscalar", "iterable",
    "nested_iters", "shares_memory", "may_share_memory", "isfortran",
    "ndarray.dump", "ndarray.dumps", "ndarray.tofile", "ndarray.tobytes", "ndarray.tolist",
    "ndarray.item", "ndarray.byteswap", "ndarray.getfield", "ndarray.setfield",
    "ndarray.setflags", "ndarray.to_device", "ndarray.view", "ndarray.resize",
}
LEGACY |= {
    f"random.{n}" for n in numpy.random.__all__
    if n != "default_rng" and not isinstance(getattr(numpy.random, n), type)
}


def status():
    """{name: "rust" | "todo" | "legacy"} for every public NumPy function."""
    names = {n for n in numpy.__all__ if callable(getattr(numpy, n)) and not isinstance(getattr(numpy, n), type)}
    for sub in ("linalg", "fft", "random"):
        names |= {f"{sub}.{n}" for n in getattr(numpy, sub).__all__
                  if not isinstance(getattr(getattr(numpy, sub), n), type)}
    names |= {f"ndarray.{n}" for n in dir(numpy.ndarray) if callable(getattr(numpy.ndarray, n)) and not n.startswith("_")}
    names |= {f"ndarray.__{n}__" for n in "add sub mul truediv floordiv mod pow matmul and or xor lshift rshift "
              "eq ne lt le gt ge neg pos abs invert getitem setitem".split()}
    rust = {p.function for p in PORTED.values()}  # np.abs is np.absolute
    others = {*REDUCTIONS, *(f"ndarray.{n}" for n in REDUCTIONS), "amax", "amin", "where", "clip", "ndarray.clip",
              "matmul", "dot", "inner", "vdot", "outer", "cross", "linalg.norm", *(f"linalg.{n}" for n in LINALG), "ndarray.dot", "ndarray.__matmul__",
              *SORTING, *(f"ndarray.{n}" for n in SORTING if hasattr(numpy.ndarray, n)), "ndarray.__getitem__", "ndarray.__setitem__",
              "ldexp", "divmod", "frexp", "modf", "round", "around", "ndarray.round",
              "isposinf", "isneginf", "nan_to_num", "isclose", "allclose", "array_equal", "array_equiv",
              "sinc", "i0", "unwrap",
              "nansum", "nanprod", "nanmin", "nanmax", "nanargmin", "nanargmax",
              "nanmean", "nanvar", "nanstd", "nancumsum", "nancumprod",
              "nanmedian", "nanpercentile", "nanquantile", "ptp", "average",
              "cumulative_sum", "cumulative_prod",
              "zeros", "zeros_like", "ones", "ones_like", "empty", "empty_like", "full", "full_like",
              "arange", "linspace", "logspace", "geomspace", "eye", "identity",
              "tri", "tril", "triu", "diag", "diagflat", "vander", "meshgrid", "indices",
              "tril_indices", "tril_indices_from", "triu_indices", "triu_indices_from",
              "diag_indices", "diag_indices_from", "mask_indices",
              "bartlett", "blackman", "hamming", "hanning", "kaiser",
              "reshape", "ndarray.reshape", "ravel", "ndarray.ravel", "ndarray.flatten",
              "transpose", "ndarray.transpose", "permute_dims", "matrix_transpose",
              "swapaxes", "ndarray.swapaxes", "moveaxis", "rollaxis", "squeeze", "ndarray.squeeze",
              "expand_dims", "atleast_1d", "atleast_2d", "atleast_3d",
              "broadcast_to", "broadcast_arrays", "broadcast_shapes",
              "concatenate", "concat", "stack", "vstack", "hstack", "dstack", "column_stack", "block",
              "split", "array_split", "hsplit", "vsplit", "dsplit", "unstack",
              "flip", "fliplr", "flipud", "rot90", "roll", "repeat", "ndarray.repeat", "tile",
              "ndim", "shape", "size",
              "diff", "ediff1d", "gradient", "trapezoid", "convolve", "correlate", "interp",
              "cov", "corrcoef", "digitize", "histogram_bin_edges", "histogram2d", "histogramdd",
              "lexsort", "isin", "intersect1d", "union1d", "setdiff1d", "setxor1d",
              "unique_all", "unique_counts", "unique_inverse", "unique_values",
              "pad", "append", "insert", "delete", "resize", "trim_zeros",
              "copy", "ndarray.copy", "copyto", "fill_diagonal", "ndarray.fill",
              "diagonal", "ndarray.diagonal", "trace", "ndarray.trace",
              "argwhere", "extract", "compress", "ndarray.compress",
              "choose", "ndarray.choose", "select", "piecewise",
              "place", "put", "ndarray.put", "putmask", "put_along_axis", "take_along_axis",
              "ravel_multi_index", "unravel_index", "ix_", "packbits", "unpackbits",
              "astype", "ndarray.astype", "ascontiguousarray", "asfortranarray",
              "asarray_chkfinite", "require", "array", "asarray", "asanyarray",
              "kron", "tensordot", "vecdot", "matvec", "vecmat", "einsum", "einsum_path",
              "linalg.cond", "linalg.cross", "linalg.diagonal", "linalg.eig", "linalg.eigvals",
              "linalg.matmul", "linalg.matrix_norm", "linalg.matrix_power", "linalg.matrix_transpose",
              "linalg.multi_dot", "linalg.outer", "linalg.tensordot", "linalg.tensorinv",
              "linalg.tensorsolve", "linalg.trace", "linalg.vecdot", "linalg.vector_norm",
              "angle", "conj", "conjugate", "imag", "real", "real_if_close",
              "iscomplex", "iscomplexobj", "isreal", "isrealobj", "sort_complex",
              "ndarray.conj", "ndarray.conjugate",
              "fft.fft", "fft.ifft", "fft.fft2", "fft.ifft2", "fft.fftn", "fft.ifftn",
              "fft.rfft", "fft.irfft", "fft.rfft2", "fft.irfft2", "fft.rfftn", "fft.irfftn",
              "fft.hfft", "fft.ihfft", "fft.fftfreq", "fft.rfftfreq", "fft.fftshift", "fft.ifftshift",
              "random.default_rng"}

    def kind(name):
        if name in PORTED or name in others or ("." not in name and getattr(numpy, name) in rust):
            return "rust"
        return "legacy" if name in LEGACY else "todo"

    return {n: kind(n) for n in sorted(names)}


if __name__ == "__main__":
    s = status()
    for kind in ("rust", "todo", "legacy"):
        print(f"{kind:7}{sum(v == kind for v in s.values()):5}")
