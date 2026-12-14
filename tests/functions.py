"""What is ported to Rust. The tests and the benchmark both read this table."""

import operator

import numpy

NUMBERS = ["?", "b", "h", "i", "l", "q", "B", "H", "I", "L", "Q", "f", "d"]

# name -> (function, number of array arguments, dtypes that run in Rust)
PORTED = {
    "ndarray.__add__": (operator.add, 2, NUMBERS),
}

# Never ported. NumPy keeps serving these in Python.
LEGACY = {"char", "strings", "ma", "rec", "matrix", "bmat", "asmatrix", "recarray", "record", "memmap",
          "datetime_as_string", "datetime_data", "busday_count", "busday_offset", "is_busday",
          "busdaycalendar", "isnat"}


def status():
    """{name: "rust" | "todo" | "legacy"} for every public NumPy function."""
    names = {n for n in numpy.__all__ if callable(getattr(numpy, n)) and not isinstance(getattr(numpy, n), type)}
    for sub in ("linalg", "fft", "random"):
        names |= {f"{sub}.{n}" for n in getattr(numpy, sub).__all__
                  if not isinstance(getattr(getattr(numpy, sub), n), type)}
    names |= {f"ndarray.{n}" for n in dir(numpy.ndarray) if callable(getattr(numpy.ndarray, n)) and not n.startswith("_")}
    names |= {f"ndarray.__{n}__" for n in "add sub mul truediv floordiv mod pow matmul and or xor lshift rshift "
              "eq ne lt le gt ge neg abs invert getitem setitem".split()}
    return {n: "rust" if n in PORTED else "legacy" if n in LEGACY else "todo" for n in sorted(names)}


if __name__ == "__main__":
    s = status()
    for kind in ("rust", "todo", "legacy"):
        print(f"{kind:7}{sum(v == kind for v in s.values()):5}")
