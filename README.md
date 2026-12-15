# numers

NumPy, being ported to Rust function by function. Early alpha.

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
  (`solve`, `inv`, `det`, `svd`, `eigh`, `qr`, `lstsq`, ...). Some are still slower than NumPy, sorting
  among them; making them fast is the current work.
- Python 3.12 to 3.15 and NumPy 2, one wheel for all of them.

```
pip install numers
```

## Rust

The crate `numers` is the same library without Python or NumPy:

```rust
use numers::Array;

let a = Array::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3])?;
let b = Array::from_vec(vec![10.0, 20.0, 30.0], &[3])?;
let c = &a * 2.0 + &b; // shapes broadcast like in NumPy
assert_eq!(c.as_slice(), &[12.0, 24.0, 36.0, 18.0, 30.0, 42.0]);
```

## License

MIT
