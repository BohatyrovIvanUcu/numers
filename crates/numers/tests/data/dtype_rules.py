"""Writes dtype_rules.txt, NumPy's answers that tests/dtype_rules.rs checks numers against.

Run with NumPy 2.x on a 64-bit little-endian Linux: python dtype_rules.py > dtype_rules.txt
Fields are separated by tabs.
"""

import itertools
import sys
import warnings

import numpy as np

warnings.simplefilter("error", DeprecationWarning)

TYPES = ["bool", "int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64",
         "float32", "float64", "complex64", "complex128"]
CASTINGS = ["no", "equiv", "safe", "same_kind", "unsafe"]
# Spellings that follow C's long, which is 32 bits on Windows.
C_LONG = {"l", "L", "long", "ulong"}
INTS = [0, 1, -1, 127, 128, 255, 256, -128, -129, 2**15, 2**16, -2**15 - 1, 2**31, 2**32,
        -2**31 - 1, 2**63 - 1, 2**63, 2**64 - 1, 2**64, -2**63, -2**63 - 1, 2**100, -2**100]
FLOATS = [0.0, 1.0, -2.5, 1e-10, 64999.0, 65000.0, 65001.0, 3.3e38, 3.4e38, 3.5e38, 1e300,
          float("inf"), float("-inf"), float("nan")]
SCALARS = [("i:%d" % v, v) for v in INTS] + [("f:%r" % v, v) for v in FLOATS] + [("c", 1j), ("true", True)]
FEW = [("i:-1", -1), ("i:300", 300), ("i:%d" % 2**63, 2**63), ("f:1.0", 1.0), ("c", 1j), ("true", True)]

out = sys.stdout


def row(*fields):
    out.write("\t".join(map(str, fields)) + "\n")


# parse
spellings = {k for k in np.sctypeDict if isinstance(k, str)} | set(np.typecodes["All"])
for ch in set(np.typecodes["All"]) | set("biufcV"):
    for n in (1, 2, 3, 4, 8, 16):
        spellings.add(ch + str(n))
spellings |= {p + s for p in "<>=|" for s in list(spellings)}
# The size is read as C's strtol does: after spaces, with a sign.
spellings |= {"", " f8", "f8 ", "a", "Int64", "float 64", "<", "i8i8", "f08", "i+8", "<<f8", "i 8",
              "i+08", "b+1", "c016", "i 08 ", "i+ 8", "f-8", "i_8", "i-8", "?1", "B1", "<int8"}
for s in sorted(spellings):
    try:
        d = np.dtype(s)
        ours = d.name if d.name in TYPES and d.byteorder != ">" else "error"
    except (TypeError, DeprecationWarning):
        ours = "error"
    body = s.lstrip("<>=|")
    row("parse", s, ours, "clong" if body in C_LONG else "")

# promote_types
for a, b in itertools.product(TYPES, TYPES):
    row("promote", a, b, np.promote_types(a, b).name)

# can_cast
for a, b, c in itertools.product(TYPES, TYPES, CASTINGS):
    row("cast", a, b, c, str(np.can_cast(a, b, c)).lower())


# result_type: numpy's type, or "error" where numpy gives object or converting a Python int to the
# result raises OverflowError, as the operation then does.
def result(args):
    values = [v for _, v in args]
    d = np.result_type(*values)
    if d.kind not in "biufc":
        return "error"
    for v in values:
        if type(v) is int:
            try:
                np.asarray(v, dtype=d)
            except OverflowError:
                return "error"
    return d.name


def check_op(t, v, expect):
    # The operation must agree with the "error" above.
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            np.add(np.ones(1, t), v)
        assert expect != "error", (t, v)
    except OverflowError:
        assert expect == "error", (t, v)


def arg_of(t):
    return (t, np.ones(1, t))


combos = [[s] for s in SCALARS]
combos += [list(p) for p in itertools.product(SCALARS, SCALARS)]
combos += [[arg_of(t), s] for t in TYPES for s in SCALARS]
combos += [[s, arg_of(t)] for t in TYPES for s in FEW]
combos += [[arg_of(t), arg_of(u), s] for t in TYPES for u in TYPES for s in FEW]
combos += [[arg_of(t), s, r] for t in TYPES for s in FEW for r in FEW]
for args in combos:
    expect = result(args)
    if len(args) == 2 and args[0][0] in TYPES and args[1][0] not in TYPES:
        check_op(args[0][0], args[1][1], expect)
    row("result", *[name for name, _ in args], expect)

# min_scalar_type: "none" for float16 and object, which numers does not have.
for name, v in SCALARS:
    if name == "c":
        continue
    d = np.min_scalar_type(v)
    row("min", name, d.name if d.name in TYPES else "none")

# common_type: "error" for float16 (no arguments) and for TypeError (bool).
for args in [[]] + [[t] for t in TYPES] + [list(p) for p in itertools.product(TYPES, TYPES)]:
    try:
        d = np.dtype(np.common_type(*[np.ones(1, t) for t in args]))
        ours = d.name if d.name in TYPES else "error"
    except TypeError:
        ours = "error"
    row("common", *args, ours)
