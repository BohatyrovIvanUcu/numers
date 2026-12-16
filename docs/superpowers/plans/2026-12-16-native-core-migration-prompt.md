# Prompt: move a module group of numers-py onto numers' own data model

> Template for one agent. Fill in **GROUP** from the table at the end. Run up to 3 agents at once,
> each on its own group. The coordinator (the main session) owns the shared files and merges.

---

You work on **numers**, a port of NumPy to Rust, at `/home/partum/Libraries/numers` (GitHub: partum55/numers).
- `crates/numers` is the pure-Rust core: `DynArray`/`Storage`/`DType` (`dyn_array.rs`, `buffer.rs`), the kernels, the dtype rules (`dtype_rules.rs`), and the layers that already work on `DynArray`: `ufunc.rs` (`numers::ufunc::call`) and `reductions.rs` (`numers::reductions::reduce`).
- `crates/numers-py` holds the PyO3 bindings, about 25k lines.
- `python/numers` is the Python package.

Write code, comments, commits and PR text in English.

## Goal

Every function, method and operator in your group works on **numers' own data model**. In native mode (`NUMERS_ARRAY=native`) the call goes like this:

```
Python args ──bridge──▶ DynArray (+ Python ints/floats as values) ──▶ core fn in crates/numers ──▶ DynArray ──bridge──▶ numers array
```

NumPy only converts at the edges. Nothing between the edges may create, read or call a NumPy array.

**Allowed NumPy:**
- a `numpy.ndarray` *input*, wrapped without a copy by `bridge::operand`/`bridge::dyn_array`;
- `to_numpy()`, `__array__` and the buffer protocol on output (the coordinator owns these);
- NumPy *scalars* for 0-d results, until stage 6 (`bridge::to_python(.., scalar = true)`). Do not build scalar types of your own;
- `numpy.errstate` reporting through `PY_UFUNC_API.PyUFunc_{clear,get}fperr` and `t.report`, until stage 6;
- the NumPy fallback for what the core can't do: opaque dtypes (str/object/datetime/non-native byte order), more than 8 dims, unported functions. "Can't" means the core returns `None`/`Err` and the binding returns `None`.

**Not allowed:** routing a function that is already ported back to NumPy to make a test pass. Make the core match NumPy instead (memory rule `no-fallback-for-slow`).

## Check first (not verified after the pilot)

The pilot (f4df06b) passed `pytest` in both modes, `cargo test -p numers`, clippy and fmt. These were **not** checked. Before anything else, the first agent (or the coordinator) runs them, fixes what fails in the core, and writes the results back into this file as baselines:

1. **`numpy_suite` in both modes.** `python tests/numpy_suite.py`, and again with `NUMERS_ARRAY=native`. The pilot changed `contiguous_strides` in the core: empty arrays now get zero strides, as in NumPy 2. `DynArray::zeros` is also used by `.npy` and printing, so default mode can regress too. The goal is 0 new failures in default mode. Record the native count and list as the baseline for the gate below.
2. **`tests/test_decompose.py::test_nothing_leaks` in native mode.**
   - It failed 2 of 3 isolated runs right after the pilot and passed in the full run. Before the pilot it passed. Status unknown.
   - Per-function probes over 2000 calls showed no linear growth. The extra memory comes only from linalg functions that return tuples: slogdet, eigh, svd and qr.
   - Check it: make `by_core` return `None` at the top, rebuild, run the test 5 times, then revert. Then decide whether this is a leak or a threshold that is too tight.
3. **Speed of `by_core`.** Run `bench/ufunc.py` (and `bench/run.py` for ufuncs) in native vs default mode, on small arrays and on mixed dtypes. `by_core` costs something on every call: a linear name search over `Ufunc::ALL`, two `Vec`s, and `astype` copies of the inputs for mixed dtypes. If small arrays are slower, fix that in the template (a lookup table `Op` → `Ufunc`, arrays on the stack, converting inside the loop instead of copying) before the groups copy it.
4. **CI** for the head of `native/3-bridge`, including the native-mode job. That job is allowed to fail, so a red run there doesn't show as a failed check: read its log. Look closely at Windows, where `long` is 32-bit and `bridge::type_num` and `usual()` decide which arrays go through the core.

### Baselines recorded (Phase 0, `5042a9d` → `814e40a`)
- **`pytest` (`tests/`)**: default mode `1145 passed`; native mode `1144 passed, 1 skipped`.
- **`numpy_suite.py` (default mode)**: `26699 passed, 32 known, 0 new, 0 did not run`.
- **`numpy_suite.py` (native mode, per-module baseline)**:
  - 15/17 modules completed cleanly: `test_nep50_promotions` (0 fail), `test_errstate` (0 fail), `test_numeric` (126 new / 2 known), `test_umath` (618 new / 5 known), `test_ufunc` (284 new / 1 known), `test_indexing` (29 new), `test_shape_base` (26 new / 2 known), `test_function_base` (313 new / 7 known), `test_einsum` (34 new / 1 known), `test_item_selection` (1 new), `test_half` (26 new), `test_scalarmath` (32 new), `test_linalg` (205 new / 8 known), `test_twodim_base` (18 new), `test_index_tricks` (7 new). Total across 15 modules: 1745 failures (1727 new, 18 known).
  - `test_array_coercion`: fixed cyclic-list stack overflow in `native.rs::to_numpy` (`depth >= 64`); remaining `test_too_large_array_error_paths` (`broadcast_to(arr, 2**62)`) aborts (`-6`) until `native.rs` replaces `to_numpy` array coercion.
  - `test_multiarray`: aborts (`-11` SIGSEGV) in `TestTemporaryElide::test_extension_incref_elide` inside NumPy's unchecked C test helper `numpy._core._multiarray_tests.incref_elide` (expects `PyArrayObject*`).
- **`test_decompose.py::test_nothing_leaks` (native mode)**: failed 2/5 isolated runs (`14916`, `14267`) and 1/5 with `by_core` disabled (`10629`); per-function probe showed 13/14 functions have 0 growth and `slogdet` is one-time warmup (`9816` in calls 200–400, `1770` warmed, `0` in calls 400–2000; full loop calls 400–1400 grew only `961` bytes). Not a leak; threshold untouched.
- **Speed of `by_core` (native mode, before → after template optimization in `814e40a`)**:
  - Added O(1) `op_to_ufunc` match + stack arrays in `by_core`, and stack scalars + L1-chunked `cast_1d` (`CHUNK = 1024`) in `numers::ufunc::call`.
  - `n=3`: `a+a` `0.76us`→`1.10us` (thin-LTO vs no-LTO build), `add(f64, f32)` `1.03us`→`1.61us`.
  - `n=100_000` mixed `add(f64, f32)`: `600.30us` → `170.26us` (`3.5x` faster).
- **Windows LLP64 audit**: `gh` CLI unauthenticated locally (CI log unavailable); audited `bridge::type_num` and `native::{from_type_num, formats}` vs `operand::Kind`: `size_of::<c_long>() == 8` vs `4` (`NPY_LONG` vs `NPY_LONGLONG`, `NPY_INT` vs `NPY_LONG`) is consistent across all paths.

### Baselines after Wave 1 (`174ad44`: shape, linalg, ops merged)
- **`pytest`**: default `1149 passed, 4 skipped`; native `1152 passed, 1 skipped`.
- **`numpy_suite.py` default**: `26698 passed, 32 known, 0 new, 0 did not run`.
- **`numpy_suite.py` native, per module** (run one module per call; `test_multiarray` and `test_array_coercion` still abort): identical to the Phase 0 counts above (1745 failures over 15 modules).

### Baselines after Wave 2 + Phase 4 (`manip`, `create`/`extra`, `complex`/`fft`/`random` + coordinator wrap-up)
- **`cargo test -p numers --release --lib`**: `69 passed, 0 failed` (full suite including `_f32_is_within_one_ulp`).
- **`pytest`**: default `1150 passed, 16 skipped`; native `1165 passed, 1 skipped` (0 failed).
- **`numpy_suite.py` default**: `26699 passed, 32 known, 0 new, 0 did not run`.
- **`numpy_suite.py` native, per module**: 1745 failures across the 15 completing modules (`1727 new, 18 known` — exact match to Phase 0/Wave 1 baseline, 0 regressions).
- **Burn-down (`crates/numers-py/src/`)**: 827 remaining matches (mostly legacy default-mode `Operand`/`fields()`/`PY_ARRAY_API` paths pending Stage 3c removal, plus `function.rs` fallback/adoption and `native.rs` view bridge).

Already verified: subclasses of `ndarray` (`numpy.ma`, `numpy.matrix`) never reach the core, because `fields()` rejects them.

## The pattern: copy commit f4df06b

Read `git show f4df06b` first. `by_core` in `crates/numers-py/src/ufunc.rs` is the template:
1. Find the core operation (`Ufunc::ALL` by name).
2. Turn each argument into the core's input:
   - an exact `int` → `Arg::Int` (overflow → `None`);
   - an exact `float` → `Arg::Float`;
   - anything else → `bridge::operand`, which returns `(DynArray, NumPy type number)`. Reject arrays whose type number is not the usual one for their dtype: `long long` next to `long` has rules of its own.
3. Ask the core for types and rules: `f.types(..)`, `can_cast`, `promote_types` from `dtype_rules`. Don't re-implement them in the binding.
4. Call the core, inside `py.detach` for large inputs (`DETACH_FROM`).
5. `Err`/`None` from the core → return `None`, and the old path or NumPy takes over.
6. Return `bridge::to_python(py, array, None, scalar)`. For `out=`, return the `out` object itself.
7. Add a test hook like `_by_core(name, *args, out=None) -> bool` and a test in `tests/test_native.py` that proves the main calls of your group take the core path (see `test_ufuncs_run_in_the_core`).

The pilot found three NumPy-fidelity bugs in the core within minutes. Expect the same in your group and fix them **in the core**:
- strides of empty arrays;
- result layout ("K" order) taken from the *given* arrays, not from converted copies;
- `float_power` always running in float64.

## Where the logic goes

Logic moves **into `crates/numers`**, as `pub fn`s on `DynArray` or in a module next to `ufunc.rs`/`reductions.rs`. This covers dtype resolution, broadcasting, `axis`/`keepdims`/`out` checks and kernel choice. Every new core function gets Rust unit tests in the same file, the way `ufunc.rs` has them. A new core module needs `pub mod` in `crates/numers/src/lib.rs`: ask the coordinator.

Your binding ends up a thin layer: parse arguments, call the bridge, call the core, call the bridge. In native mode a migrated function no longer goes through these:
- `fields()` / `Fields`;
- `Operand` / `Kind` / `with_type!`;
- `new_array` / `new_scalar` (except via `to_python`);
- `PY_ARRAY_API`;
- `npyffi` type numbers.

The old `Operand` path stays only for default mode (the `numpy.ndarray` subclass), until stage 3c removes it.

## Files

- **You own:** only the files of your GROUP, the core modules you add for it, and your group's test files.
- **The coordinator owns:** `bridge.rs`, `native.rs`, `array.rs`, `operand.rs`, `function.rs`, both `lib.rs`, `python/numers/*`, CI. Need a change there? Write the exact diff in your final report. Don't edit them: last round, three agents blocked on each other's files.

## Shared helpers: frozen signatures

These are used across groups. Add new helpers next to them, but don't change or remove them. If one has to change, ask the coordinator:
- `sort.rs`: `array`, `target`, `none_is_null`, `position`, `items`, `tuple`, `row`, `integers`, `is_text`, `pick_axis`
- `reduce.rs`: `flag`, `integer`, `is_dtype`, `Params`, `Reduction`, `lost_axes`, `norm`, `replace`, `ufunc_reduce`
- `ufunc.rs`: `new_array`, `new_scalar`, `memory_order`, `common`, `call`, `Op`, `DETACH_FROM`, `WARN_ON_WRITE`
- `linalg.rs`: `watched`, `Product`, `product`, `product_into`, `outer`, `cross`, `via_method`
- others: `create_fn::parse_dtype`, `shape_fn::{view_from, raw_info, parse_order_cf, matrix_transpose}`, `index::{nonzero, columns, select}`, `manip_fn::{Casting, can_cast, parse_casting, diagonal_impl, trace_impl}`, `decompose::tuple`, `complex_fn::{ComplexArray, ComplexKind}`, `linalg_fn::{matvec_impl, vecdot_impl, vecmat_impl}`

Find them all with `rg -n "use crate::" crates/numers-py/src`.

## Start

```sh
git fetch origin
git switch -c native/4-<group> origin/native/3-bridge
git log --oneline -1   # must be f4df06b or later; stop and report if not
```

Last round, an agent's worktree started at `main`. Check before editing anything.

## Gates (all of them, before the PR)

```sh
# Build: fail loudly. Never pipe the build into tail, or tests run on a stale .so.
CARGO_BUILD_JOBS=4 .venv/bin/maturin develop --release -q || exit 1
cargo test -p numers --release --lib
cargo clippy --workspace --all-targets --release -- -D warnings
cargo fmt --check
.venv/bin/python -m pytest tests -q -p no:cacheprovider                        # baseline: 1145 passed
NUMERS_ARRAY=native .venv/bin/python -m pytest tests -q -p no:cacheprovider    # baseline: 1144 passed, 1 skipped
.venv/bin/python tests/numpy_suite.py                                           # 0 new failures
NUMERS_ARRAY=native .venv/bin/python tests/numpy_suite.py                       # not worse than the baseline from "Check first"
```

- No test that passes now may fail. `test_decompose::test_nothing_leaks`: see "Check first"; don't raise its threshold to make it pass.
- `bench/run.py` for your group's functions before and after. Not slower.
- Burn-down: `rg -c "numpy|PyArray|npyffi|fields\(|Operand|PY_ARRAY_API" <your files>` before and after, in the PR body.

## Deliverable

A PR `native/4-<group>` → `native/3-bridge`, not merged. Its body:
- which functions now go through the core, and which still fall back and why;
- the core bugs you fixed;
- the gate results;
- the burn-down numbers;
- the diffs you need in coordinator-owned files.

## Groups (by size; burn-down baseline = NumPy references before the pilot)

| GROUP | Files | Lines | Refs | Notes |
|---|---|---|---|---|
| ops | `ufunc.rs` (rest: ldexp, divmod/frexp/modf, clip, matmul, `ufunc_reduce`), `ops.rs`, `reduce.rs`, `select.rs` | 2.4k | 38 | `reduce.rs` → `numers::reductions::reduce`, which exists and isn't wired yet. Do this group first: it sets the pattern for methods (`a.sum()`) and in-place operators. |
| manip | `manip_fn.rs` | 3.8k | 9 | Alone: the biggest file. |
| shape | `shape_fn.rs`, `index.rs`, `sort.rs` | 3.3k | 27 | Views must stay views of the same `Storage` (`DynArray::view/permute/slice/reshape`). |
| linalg | `linalg.rs`, `linalg_fn.rs`, `decompose.rs` | 2.5k | 59 | |
| create | `create_fn.rs`, `nan_fn.rs`, `math_fn.rs`, `extra_fn.rs` | 6.1k | 58 | |
| complex | `complex_fn.rs`, `fft_fn.rs`, `random_fn.rs` | 4.0k | 21 | `DType::C64/C128` exist in the core. |

**Coordinator only:** `function.rs` (259 refs: the fallback machinery) and `native.rs`, last, once the groups have landed. Then comes stage 3c: drop default mode, delete the `Operand` path, and rename after the user decides.
