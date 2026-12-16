# `numers` v2 Phase B Plan — Track A (Core Engine & Coordination)

Branch: `v2/clean-core` (subagents work on `v2/phase-b-*` branches merged sequentially into `v2/clean-core`).
Prerequisite: Phase A foundation committed on `v2/clean-core`.

## Core Rules
1. **Single public type**: every public API operates on `crate::Array`, `crate::Scalar`, `crate::DType`, `crate::Layout`, `crate::Error`, and `crate::ErrState`. Remove all `*_dyn` suffixes and `DynArray` aliases by the end of Phase B.
2. **Minimize `unsafe`**: isolate `unsafe` strictly inside the trusted core (`storage.rs`, `array.rs`, `scalar.rs`, `kernels/walk.rs`, SIMD kernels). Domain modules must use safe strided helpers on `Array` / `kernels/walk.rs` and avoid unnecessary `unsafe` blocks or `kernels::typed`.
3. **Full 64D support**: support arbitrary ranks up to `MAX_NDIM = 64` (no hardcoded `[_; 8]` assumptions).
4. **Do NOT touch friend-owned files** while the friend is working on `v2/phase-b-friend`:
   - `crates/numers/src/complex.rs`
   - `crates/numers/src/fft.rs`
   - `crates/numers/src/linalg.rs`
   - `crates/numers/src/random.rs`

---

## Work Packages (Track A)

### A0. Trusted-Core Safe Primitives (`array.rs` + `kernels/walk.rs`)
Add safe, reusable strided primitives so domain modules avoid `unsafe` raw pointer arithmetic:
- `Array::map_unary<I: Item, O: Item>(...)` / `Array::for_each_strided<T: Item>(...)`
- Safe broadcasting / multi-input `walk` wrappers over `&[&Array]` returning `Result<()>` (supporting up to `MAX_NDIM = 64` with stack arrays for `<= 8` dims).
- Clean `Item`-checked read/write line iterators (`for_each_row`) for reductions, sorts, and manipulations.

### A1. Universal Functions & Reductions (`ufunc.rs` + `reduce.rs`)
Consolidate `ufunc.rs` + `ops_dyn.rs` + `reductions.rs` + `nan_dyn.rs` onto unified `Array`:
- Remove `ops_dyn.rs`, `reductions.rs`, `nan_dyn.rs` after merging into `ufunc.rs` and `reduce.rs`.
- Add **`Complex<f32>` (`C64`) and `Complex<f64>` (`C128`)** support to `ufunc` (arithmetic, comparisons, conjugates/abs, elementary math via `kernels/math.rs` / `complex`) and `reduce` (`sum`, `prod`, `mean`, `var`, `std`, `cumsum`, `cumprod`, `any`, `all`).
- Wire `crate::err_state::report` for all floating-point error flags (`DIVIDE`, `OVER`, `UNDER`, `INVALID`) inside `ufunc` and `reduce` instead of returning sentinel errors for warnings.
- Add ufunc methods on `Ufunc`: `accumulate`, `outer`, `at` (and `where=` / `out=` support).
- Comprehensive Rust unit tests for 64D, complex ufuncs, `ErrState` (`Ignore`/`Warn`/`Raise`), `accumulate`/`outer`/`at`, and NaN reductions.

### A2. Shape, Generalized Indexing & Sorting (`shape.rs` + `index.rs` + `sort.rs`)
Consolidate `shape_dyn.rs`, `index_dyn.rs`, and `sort_dyn.rs` onto unified `Array`:
- Implement a clean, complete indexing engine in `index.rs`:
  ```rust
  pub enum IndexItem {
      Int(isize),
      Slice { start: Option<isize>, stop: Option<isize>, step: Option<isize> },
      NewAxis,
      Ellipsis,
      BoolMask(Array),
      IntArray(Array),
  }
  pub enum IndexOutput {
      Array(Array),
      Scalar(Scalar),
  }
  ```
  - `Array::get(&self, key: &[IndexItem]) -> Result<IndexOutput>` (zero-copy view for basic keys, scalar for full integer indexing, gathered copy for boolean masks and broadcasted fancy integer arrays).
  - `Array::set(&self, key: &[IndexItem], value: Value) -> Result<()>` (in-place write with overlap safety + broadcasting for both basic views and boolean/fancy indexing).
- Put core shape methods directly on `Array` (`reshape_copy`, `ravel`, `flatten`, `swapaxes`, `moveaxis`, `rollaxis`, `squeeze`, `expand_dims`, `broadcast_arrays`, `split`, `flip`, `rot90`, `roll`, `repeat`, `tile`) and free functions (`concatenate`, `stack`, `vstack`, `hstack`, `dstack`, `block`).
- Move `sort`, `argsort`, `partition`, `argpartition`, `searchsorted`, `median`, `percentile`, `quantile`, `unique` into `sort.rs`.

### A3. Creation, Manipulation & Math Helpers (`create.rs` + `manip.rs` + `math_fn.rs`)
Consolidate `create_dyn.rs`, `manip_dyn.rs`, `extra_dyn.rs`, and `math_dyn.rs` onto unified `Array` (using A0 safe primitives, zero unnecessary `unsafe`):
- `create.rs`: `zeros_like`, `ones_like`, `empty_like`, `full_like`, `arange`, `linspace`, `logspace`, `geomspace`, `eye`, `identity`, `tri`, `tril`, `triu`, `diag`, `diagflat`, `vander`, `meshgrid`, `indices`, `tril_indices*`, `triu_indices*`, `diag_indices*`, `mask_indices`, window functions.
- `manip.rs`: `copyto`, `astype`, `pad`, `append`, `insert`, `delete`, `resize`, `trim_zeros`, `fill_diagonal`, `argwhere`, `extract`, `compress`, `choose`, `select`, `put`, `place`, `putmask`, `take_along_axis`, `put_along_axis`, `ravel_multi_index`, `unravel_index`, `ix`, `packbits`, `unpackbits`.
- `math_fn.rs`: `round`, `isposinf`, `isneginf`, `nan_to_num`, `isclose`, `allclose`, `array_equal`, `array_equiv`, `sinc`, `i0`, `unwrap`, `diff`, `ediff1d`, `gradient`, `trapezoid`, `convolve`, `correlate`, `interp`, `cov`, `corrcoef`, `digitize`, `histogram*`, `lexsort`, set ops (`isin`, `intersect1d`, `union1d`, `setdiff1d`, `setxor1d`, `unique_*`).

### A4. Merge Friend's Branch & Final Core Cleanup
1. Merge `v2/phase-b-friend` (`complex.rs`, `fft.rs`, `linalg.rs`, `random.rs`) into `v2/clean-core`.
2. Delete all remaining `*_dyn.rs` files (`complex_dyn`, `create_dyn`, `decompose_dyn`, `extra_dyn`, `index_dyn`, `linalg_dyn`, `manip_dyn`, `math_dyn`, `nan_dyn`, `ops_dyn`, `random_dyn`, `shape_dyn`, `sort_dyn`) and `reductions.rs`.
3. Remove `pub(crate) type DynArray = Array;` and wire clean `crates/numers/src/lib.rs` exports for all domain modules + `Array` methods.
4. Migrate remaining `crates/numers/tests/*.rs` (`elementwise`, `linalg`, `decompose`, `reduce`, `shape`, `sort`, `create_wave1c`, `math_wave1a`, `nan_wave1b`, `extra_wave1e`, `manip_wave1db`, `shape_wave1da`, `linalg_wave2`, `complex_fft_wave3`, `random_wave4`) to unified `Array`.
5. Remove `kernels/typed.rs` (`Array<T>`, `View<'a, T>`) once nothing references it, remove `#![allow(dead_code, ...)]` from `kernels/mod.rs`, and delete dead `Array<T>` wrapper code from `kernels/*.rs`.

## Verification Gates (`crates/numers`)
```sh
cargo fmt -p numers --check
CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 CARGO_BUILD_JOBS=4 cargo clippy -p numers --all-targets --release -- -D warnings
CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 CARGO_BUILD_JOBS=4 cargo test -p numers --release --lib
CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 CARGO_BUILD_JOBS=4 cargo test -p numers --release --tests
CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 CARGO_BUILD_JOBS=4 cargo test -p numers --release --doc
```
