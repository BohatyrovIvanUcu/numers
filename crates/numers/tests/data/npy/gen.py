"""Writes the .npy files that tests/npy.rs compares with. Run once with NumPy:

    python crates/numers/tests/data/npy/gen.py
"""

from pathlib import Path

import numpy as np

out = Path(__file__).parent


def save(name, a, version=None):
    if version is None:
        np.save(out / f"{name}.npy", a)
    else:
        with open(out / f"{name}.npy", "wb") as f:
            np.lib.format.write_array(f, a, version=version)


k = np.arange(12)
# Every dtype, 3x4, values k*3 - 5 (signed), k*3 (unsigned), k/2 - 2 (float), k/2 - 2 - k*1j.
save("b1", k % 3 == 0)
for t in ["i1", "i2", "i4", "i8"]:
    save(t, (k * 3 - 5).astype(t).reshape(3, 4))
for t in ["u1", "u2", "u4", "u8"]:
    save(t, (k * 3).astype(t).reshape(3, 4))
for t in ["f4", "f8"]:
    save(t, (k / 2 - 2).astype(t).reshape(3, 4))
for t in ["c8", "c16"]:
    save(t, (k / 2 - 2 - k * 1j).astype(t).reshape(3, 4))

f8 = (k / 2 - 2).reshape(3, 4)
save("f8_fortran", np.asfortranarray(f8))
save("f8_strided", f8[:, ::2])
save("f8_0d", np.array(3.5))
save("f8_empty", np.zeros((0, 5)))
save("u1_empty_wide", np.zeros((123456, 0), np.uint8))
save("f8_6d", np.zeros((1, 2, 1, 2, 1, 2)))
# More dimensions than numers has.
save("f8_9d", np.zeros((1,) * 9))

# Read only: numers writes native order and format 1.0.
save("f8_be", f8.astype(">f8"))
save("i4_be", (k * 3 - 5).astype(">i4").reshape(3, 4))
save("c16_be", (k / 2 - 2 - k * 1j).astype(">c16").reshape(3, 4))
save("f8_fortran_be", np.asfortranarray(f8.astype(">f8")))
save("f8_v2", f8, (2, 0))
save("f8_v3", f8, (3, 0))
