<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/partum55/numers/main/docs/assets/logo-dark.svg">
    <img src="https://raw.githubusercontent.com/partum55/numers/main/docs/assets/logo-light.svg" alt="numers" width="420">
  </picture>
</p>

<p align="center">
  <b>NumPy, being ported to Rust function by function.</b><br>
  Write <code>import numers as np</code>: what is ported runs in Rust, everything else still runs in NumPy.
</p>

<p align="center">
  <a href="https://github.com/partum55/numers/actions/workflows/ci.yml"><img src="https://github.com/partum55/numers/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/python-3.12%E2%80%933.15-3776ab" alt="Python 3.12 to 3.15">
  <img src="https://img.shields.io/badge/numpy-2.x-013243" alt="NumPy 2">
  <img src="https://img.shields.io/badge/rust-1.89%2B-b7410e" alt="Rust 1.89+">
  <img src="https://img.shields.io/badge/status-alpha-orange" alt="Early alpha">
  <a href="https://github.com/partum55/numers/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue" alt="MIT license"></a>
</p>

```python
import numers as np

a = np.arange(1_000_000.0)
np.exp(a / 1e6).sum()   # runs in Rust
np.fft.fft(a)           # not ported yet: runs in NumPy
```

- **Drop-in.** Everything NumPy has works: what is ported runs in Rust, the rest in NumPy. Results,
  scalar types and warnings match NumPy; the last bit of a float may differ, as it does between
  NumPy builds.
- **Arrays are `numers.Array`,** a subclass of `numpy.ndarray`, so pandas, SciPy, scikit-learn and
  matplotlib take them. `isinstance(a, np.ndarray)` is true, `type(a) is np.ndarray` is not.
- **Ported so far:** elementwise math and comparisons, reductions, shapes and indexing, `matmul` and
  `dot`, sorting and searching, `unique`, `median`, `percentile`, `histogram`, and `numpy.linalg`
  (`solve`, `inv`, `det`, `svd`, `eigh`, `qr`, `lstsq`, ...).
- Python 3.12 to 3.15 and NumPy 2, one wheel for all of them.

## Benchmarks

Measured, not estimated: every bar is NumPy's median time divided by numers' on the same array,
with each result checked against NumPy before it is timed.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/partum55/numers/main/docs/assets/bench-ops-dark.svg">
  <img src="https://raw.githubusercontent.com/partum55/numers/main/docs/assets/bench-ops-light.svg" alt="Speedup of numers over NumPy for 20 operations on 1,000,000 float64 elements: up to 5.9 times faster for where, 0.41 times for sort">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/partum55/numers/main/docs/assets/bench-sizes-dark.svg">
  <img src="https://raw.githubusercontent.com/partum55/numers/main/docs/assets/bench-sizes-light.svg" alt="Speedup of numers over NumPy from 100 to 10 million elements for std, cumsum, add and sort">
</picture>

- **Faster:** `where`, boolean masks, `cumsum`, `median`, `std` and `histogram`, reductions on
  small arrays, where numers spends less time per call before the loop starts, and elementwise math
  from 128K elements, where numers splits the work between threads: at 1M elements `a + b` is 2.2×,
  `exp` 1.34× and `log` 1.86×.
- **Slower, and the current work:** `exp`, `log` and `tanh` below 128K elements, where numers runs
  them on one thread and NumPy's loops are faster per core (0.5× to 0.6×), and `sort` and `unique`
  (about 0.4×, a radix sort is planned). numers puts a matrix product on threads only from
  1024×1024, while NumPy's `a @ b` uses every core through OpenBLAS: at 512×512 that is 0.43×, and
  1.09× with NumPy on one thread too.

All numbers, including the matrix functions, are in [`bench/results.md`](https://github.com/partum55/numers/blob/main/bench/results.md).
They come from a 4-thread Intel Xeon at 2.3 GHz with AVX-512 in a cloud VM, so yours will differ. To measure
on your machine and redraw the charts:

```bash
uv venv && source .venv/bin/activate
uv pip install maturin numpy
maturin develop --release
python bench/readme.py          # writes bench/results.json, add --one-thread to pin NumPy's BLAS
python bench/charts.py          # redraws docs/assets/bench-*.svg and bench/results.md
```

## Install

```bash
pip install numers
# or
uv add numers
```

Wheels are built for Linux (x86_64, aarch64), Windows (x64) and macOS (Intel, Apple silicon). Elsewhere
pip builds from source, which needs Rust 1.89+. For Rust: `cargo add numers`.

One build runs on every processor of its platform: the loops are compiled for AVX-512, AVX2 and
plain x86-64, and the best one is picked when numers starts. Arrays from 128K elements are split
between threads, one per logical processor; `NUMERS_NUM_THREADS=1` turns that off. Either way
the results are the same, to the bit.

## Rust

The crate `numers` is the same library without Python or NumPy:

```rust
use numers::Array;

let a = Array::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3])?;
let b = Array::from_vec(vec![10.0, 20.0, 30.0], &[3])?;
let c = &a * 2.0 + &b; // shapes broadcast like in NumPy
assert_eq!(c.as_slice(), &[12.0, 24.0, 36.0, 18.0, 30.0, 42.0]);
```

## Status

Early alpha. Next up is speed where numers is still behind: faster `power`, `sin` and the
other transcendental functions, threads for more reductions, and a radix sort.

## License

MIT
