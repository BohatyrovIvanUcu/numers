# Stage 5 Roadmap: Porting Remaining NumPy Functions

**Goal:** Port all remaining non-legacy NumPy functions to Rust (`numers` core crate + `numers-py` Python bindings), keeping a clean modular structure and matching NumPy's results, dtypes, scalar types, and warnings.

## Legacy / Stays-in-NumPy Boundary (`tests/functions.py`)

Excluded from Rust porting (permanently served by NumPy in Python):
- **Deprecated / legacy APIs:** `char`, `strings`, `ma`, `rec`, `matrix`, `bmat`, `asmatrix`, `recarray`, `record`, `memmap`, `fix`, `datetime_as_string`, `datetime_data`, `busday_count`, `busday_offset`, `is_busday`, `busdaycalendar`, `isnat`, `poly*` (`poly`, `polyadd`, `polyder`, `polydiv`, `polyfit`, `polyint`, `polymul`, `polysub`, `polyval`, `roots`), and legacy module-level `random.*` (`RandomState` compatibility functions, except `random.default_rng`).
- **Python-only runtime, formatting, dtype-introspection, and file-I/O utilities:** `test`, `info`, `show_config`, `show_runtime`, `get_include`, `array2string`, `array_repr`, `array_str`, `format_float_positional`, `format_float_scientific`, `printoptions`, `get_printoptions`, `set_printoptions`, `save`, `savez`, `savez_compressed`, `load`, `loadtxt`, `savetxt`, `genfromtxt`, `fromregex`, `frompyfunc`, `apply_along_axis`, `apply_over_axes`, `fromiter`, `fromfunction`, `frombuffer`, `fromfile`, `fromstring`, `from_dlpack`, `seterr`, `geterr`, `seterrcall`, `geterrcall`, `setbufsize`, `getbufsize`, `can_cast`, `result_type`, `promote_types`, `min_scalar_type`, `common_type`, `isdtype`, `issubdtype`, `typename`, `mintypecode`, `isscalar`, `iterable`, `nested_iters`, `shares_memory`, `may_share_memory`, `isfortran`, and object/I/O/metadata `ndarray` methods (`dump`, `dumps`, `tofile`, `tobytes`, `tolist`, `item`, `byteswap`, `getfield`, `setfield`, `setflags`, `to_device`, `view`, `resize`).

## Waves

1. **Wave 1a — Remaining Elementwise Ufuncs & Math (27 functions/methods):**
   `fmod`, `gcd`, `lcm`, `bitwise_count`, `heaviside`, `logaddexp`, `logaddexp2`, `nextafter`, `spacing`, `float_power`, `ldexp`, `divmod`, `frexp`, `modf`, `round`, `around`, `ndarray.round`, `isposinf`, `isneginf`, `nan_to_num`, `isclose`, `allclose`, `array_equal`, `array_equiv`, `sinc`, `i0`, `unwrap`.
2. **Wave 1b — NaN-Aware Reductions & Cumulative Ops:**
   `nansum`, `nanprod`, `nanmin`, `nanmax`, `nanargmin`, `nanargmax`, `nanmean`, `nanvar`, `nanstd`, `nancumsum`, `nancumprod`, `nanmedian`, `nanpercentile`, `nanquantile`, `ptp`, `average`, `cumulative_sum`, `cumulative_prod`.
3. **Wave 1c — Array Creation & Builders:**
   `zeros`, `ones`, `empty`, `full`, `zeros_like`, `ones_like`, `empty_like`, `full_like`, `arange`, `linspace`, `logspace`, `geomspace`, `eye`, `identity`, `tri`, `tril`, `triu`, `diag`, `diagflat`, `vander`, `meshgrid`, `indices`, `tril_indices`, `tril_indices_from`, `triu_indices`, `triu_indices_from`, `diag_indices`, `diag_indices_from`, `mask_indices`, `bartlett`, `blackman`, `hamming`, `hanning`, `kaiser`.
4. **Wave 1d — Shape, Manipulation, Views & Indexing:**
   `reshape`, `ravel`, `flatten`, `transpose`, `permute_dims`, `matrix_transpose`, `swapaxes`, `moveaxis`, `rollaxis`, `squeeze`, `expand_dims`, `atleast_1d`, `atleast_2d`, `atleast_3d`, `broadcast_arrays`, `broadcast_shapes`, `broadcast_to`, `concatenate`, `concat`, `stack`, `vstack`, `hstack`, `dstack`, `column_stack`, `block`, `split`, `array_split`, `hsplit`, `vsplit`, `dsplit`, `unstack`, `flip`, `fliplr`, `flipud`, `rot90`, `roll`, `repeat`, `tile`, `pad`, `append`, `insert`, `delete`, `trim_zeros`, `copy`, `copyto`, `fill`, `fill_diagonal`, `diagonal`, `trace`, `argwhere`, `extract`, `compress`, `choose`, `select`, `piecewise`, `place`, `put`, `putmask`, `put_along_axis`, `take_along_axis`, `ravel_multi_index`, `unravel_index`, `ix_`, `packbits`, `unpackbits`, `astype`, `ascontiguousarray`, `asfortranarray`, and corresponding `ndarray.*` methods.
5. **Wave 1e — 1D Numerical, Stats, Set & Sorting Extras:**
   `diff`, `ediff1d`, `gradient`, `trapezoid`, `convolve`, `correlate`, `interp`, `cov`, `corrcoef`, `digitize`, `histogram_bin_edges`, `histogram2d`, `histogramdd`, `lexsort`, `isin`, `intersect1d`, `union1d`, `setdiff1d`, `setxor1d`, `unique_all`, `unique_counts`, `unique_inverse`, `unique_values`.
6. **Wave 2 — Remaining `numpy.linalg` & Tensor Ops:**
   `cond`, `eig`, `eigvals`, `matrix_norm`, `vector_norm`, `matrix_power`, `multi_dot`, `tensordot`, `tensorinv`, `tensorsolve`, `vecdot`, `matvec`, `vecmat`, `kron`, `einsum`, `einsum_path`, plus `linalg.cross`, `linalg.diagonal`, `linalg.matmul`, `linalg.matrix_transpose`, `linalg.outer`, `linalg.trace`.
7. **Wave 3 — Complex Dtypes & `numpy.fft`:**
   `complex64`, `complex128`, `real`, `imag`, `conj`, `conjugate`, `angle`, `real_if_close`, `iscomplex`, `iscomplexobj`, `isreal`, `isrealobj`, `sort_complex`, and all 18 `numpy.fft.*` functions.
8. **Wave 4 — Modern `numpy.random.Generator`:**
   `PCG64` bit generator and `Generator` distribution methods in Rust.
