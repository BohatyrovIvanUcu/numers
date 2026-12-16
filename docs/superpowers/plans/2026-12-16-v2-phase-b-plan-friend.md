# `numers` v2 Phase B Plan — Track B (Friend's Parallel Work Package)

Self-contained guide for implementing the **`complex`**, **`fft`**, **`linalg`**, and **`random`** modules on top of the clean Phase A foundation in `crates/numers`.

---

## 1. Context & Architecture You Are Building On

Branch off `v2/clean-core` (once Phase A is committed):

```sh
git fetch origin
git switch -c v2/phase-b-friend origin/v2/clean-core
```

Pure-Rust core (`crates/numers`): **zero Python**, **zero NumPy** (`Cargo.toml` depends only on `rayon` and `faer`).

### Foundation APIs Available to You (`crate::*`)
- `crate::Array` (`array.rs`): the single unified dynamic array type (`Arc<Storage>`, byte offset, `DType`, hybrid `Layout` up to `MAX_NDIM = 64` with stack-inline `<= 8` dims, `writeable`).
  - Constructors: `Array::new`, `zeros`, `ones`, `empty`, `full`, `from_vec<T: Item>`, `from_scalar`.
  - Metadata & raw access: `dtype()`, `ndim()`, `shape()`, `strides()`, `element_strides()`, `len()`, `is_empty()`, `itemsize()`, `is_writeable()`, `set_read_only()`, `as_ptr()`, `is_c_contiguous()`, `is_f_contiguous()`, `shares_storage(&other)`, `as_raw<T>()`, `as_raw_mut<T>()`, `to_vec<T>()`, `as_mut_slice<T>()`.
  - Zero-copy views: `view(delta, shape, strides)`, `view_with_dtype(dtype, delta, shape, strides)`, `permute(perm)`, `t()`, `m_t()`, `slice(axis, start, step, len)`, `reshape(shape)`, `broadcast_to(shape)`.
  - Copies & scalars: `copy(Order)`, `copy_with(CopyOrder)`, `get_scalar(&idx)`, `set_scalar(&idx, Scalar)`, `item_flat(i)`.
- `crate::Scalar` (`scalar.rs`): `Copy` 16/24-byte typed value (`Bool`, `I8..I64`, `U8..U64`, `F32`, `F64`, `C64`, `C128`) with `cast_checked`, `cast_unsafe`, `to_f64`, `to_c128`, `to_i64`.
- `crate::DType` (`dtype.rs`): `DType::parse`, `promote_types`, `can_cast`, `result_type`, `common_type`, `Complex<f32>` (`C64`), `Complex<f64>` (`C128`), predicates (`is_float`, `is_complex`, `is_integer`, `is_opaque`).
- `crate::Layout` / `Dims` / `Strides` (`layout.rs`): `Order::{C, F}`, `CopyOrder::{C, F, A, K}`, `INLINE_NDIM = 8`, `MAX_NDIM = 64`, `broadcast_shapes`, `broadcast_strides`, `axis_order`, `contiguous_strides`.
- `crate::err_state` (`err_state.rs`): `FpFlags`, `report(flags, op)`.
- `crate::Error` / `crate::Result<T>` (`error.rs`): use semantic errors (`Error::ShapeMismatch`, `Error::ReadOnly`, `Error::Singular`, `Error::NotPositiveDefinite`, `Error::NoConvergence`, `Error::AxisOutOfRange`, `Error::CastError`, `Error::InvalidValue`, etc.).
- Existing reference implementations & kernels you can reuse/port directly from:
  - Old dynamic wrappers: `crates/numers/src/{complex_dyn.rs, linalg_dyn.rs, decompose_dyn.rs, random_dyn.rs}`
  - Private kernels: `crates/numers/src/kernels/{complex.rs, fft.rs, linalg.rs, linalg_extra.rs, decompose.rs, random.rs, random_dist.rs, walk.rs, element.rs, shape.rs, reduce.rs}`

---

## 2. Files You Own vs. Files You Must NOT Touch

### Your Owned Files (create these 4 clean modules + comprehensive unit tests inside each)
1. **`crates/numers/src/complex.rs`**
   - Re-export `pub use crate::kernels::complex::Complex;` (or define/move clean `Complex<T>` API cleanly).
   - Functions operating on `&Array` / `Result<Array>`:
     - `real(a: &Array) -> Result<Array>` (zero-copy view for complex inputs; returns view/clone for real inputs)
     - `imag(a: &Array) -> Result<Array>` (zero-copy view for complex inputs; read-only zeros for real inputs)
     - `real_if_close(a: &Array, tol: f64) -> Result<Option<Array>>` (zero-copy view when imaginary part within tolerance)
     - `conj(a: &Array, out: Option<&Array>) -> Result<Array>`
     - `angle(a: &Array, deg: bool) -> Result<Array>`
     - `iscomplex(a: &Array) -> Result<Array>` (`Bool`)
     - `isreal(a: &Array) -> Result<Array>` (`Bool`)
     - `iscomplexobj(a: &Array) -> bool`
     - `isrealobj(a: &Array) -> bool`
     - `sort_complex(a: &Array) -> Result<Array>`

2. **`crates/numers/src/fft.rs`** (split out cleanly from `complex_dyn.rs` + `kernels/fft.rs`)
   - Re-export `pub use crate::kernels::fft::Norm;`
   - All 18 NumPy FFT functions operating on `&Array` -> `Result<Array>`:
     - `fft`, `ifft`, `fft2`, `ifft2`, `fftn`, `ifftn`
     - `rfft`, `irfft`, `rfft2`, `irfft2`, `rfftn`, `irfftn`
     - `hfft`, `ihfft`
     - `fftfreq`, `rfftfreq`
     - `fftshift`, `ifftshift`
   - Clean helper structs/defaults for optional `n`/`s`, `axes`, `norm`.

3. **`crates/numers/src/linalg.rs`** (consolidating `linalg_dyn.rs` + `decompose_dyn.rs`)
   - Re-export / define clean enums & result types: `Product`, `Lstsq`, `Eig`, `EigVals`, `EinsumOptimize`, `MatrixNormOrd`.
   - Matrix & vector products / contractions on `&Array` -> `Result<Array>`:
     - `dot`, `vdot`, `inner`, `outer`, `cross`, `matmul`, `matvec`, `vecmat`, `vecdot`, `kron`, `tensordot`, `multi_dot`, `einsum`, `einsum_path`
   - Norms, rank, powers, indexing on `&Array`:
     - `norm`, `vector_norm`, `matrix_norm`, `cond`, `matrix_power`, `matrix_rank`, `diagonal`, `trace`
   - Linear solvers & decompositions (`f32` -> `f32`/`C64`, others -> `f64`/`C128` matching `decompose_dyn`):
     - `solve`, `inv`, `pinv`, `det`, `slogdet`, `cholesky`, `qr`, `svd`, `svdvals`, `eigh`, `eigvalsh`, `eig`, `eigvals`, `tensorsolve`, `tensorinv`, `lstsq`
   - Note: `load_f64` / `store_f64` currently use `kernels::typed::{Array, View}`; avoid introducing new uses of `kernels::typed`, and eliminate them where practical.

4. **`crates/numers/src/random.rs`** (consolidating `random_dyn.rs` + `kernels/random.rs` + `kernels/random_dist.rs`)
   - Expose clean `pub struct Generator`, `pub struct Pcg64`, `pub struct SeedSequence`, `pub struct BitBuffer`, `pub enum MvNormMethod` directly in `crates/numers/src/random.rs`.
   - Make `Generator` array-generating methods (`random`, `integers`, `normal`, `standard_normal`, `uniform`, `exponential`, `standard_exponential`, `gamma`, `standard_gamma`, `beta`, `binomial`, `poisson`, `multivariate_normal`, `choice`, `permutation`, `shuffle`, `permuted`, etc.) directly accept/return `crate::Array` (no `kernels::typed::Array<T>` in public signatures!).
   - Optional bonus: replace Box-Muller in `Generator::standard_normal` with NumPy's Ziggurat algorithm for bit-for-bit NumPy `default_rng(seed).normal()` reproducibility!

### Minimal Touch in `crates/numers/src/lib.rs`
To avoid merge conflicts with Track A:
- Add **only** the 4 module declarations in `crates/numers/src/lib.rs`:
  ```rust
  pub mod complex;
  pub mod fft;
  pub mod linalg;
  pub mod random;
  ```
- **Do NOT delete** `complex_dyn.rs`, `linalg_dyn.rs`, `decompose_dyn.rs`, or `random_dyn.rs`, and **do NOT change** existing re-exports in `lib.rs` — Track A will clean them up during the final Phase B merge so neither branch breaks mid-flight.

### Forbidden Files (Owned by Track A — DO NOT MODIFY)
- Foundation: `array.rs`, `layout.rs`, `dtype.rs`, `scalar.rs`, `storage.rs`, `error.rs`, `err_state.rs`, `print.rs`, `io.rs`, `kernels/walk.rs`, `kernels/mod.rs`
- Other domain modules: `ufunc.rs`, `reductions.rs`, `ops_dyn.rs`, `shape_dyn.rs`, `index_dyn.rs`, `sort_dyn.rs`, `create_dyn.rs`, `manip_dyn.rs`, `math_dyn.rs`, `nan_dyn.rs`, `extra_dyn.rs`
- Python crate & package: `crates/numers-py/*`, `python/*`

---

## 3. Coding Standards & `unsafe` Policy

- **Public API style**: use `&Array` (not `&DynArray`), `Result<Array>`, `Scalar`, `Order` / `CopyOrder`, `Error`.
- **Minimize `unsafe`**:
  - Prefer safe `Array` APIs (`to_vec`, `from_vec`, `as_mut_slice`, `view`, `view_with_dtype`, `permute`, `copy`, `get_scalar`, `set_scalar`, `is_aligned`, `is_writeable`).
  - Only use `unsafe` when calling an existing low-level `kernels::*` function that requires raw pointers, and add a clear `// SAFETY:` comment explaining why bounds, alignment, mutability, and aliasing invariants hold (from `Array`).
  - Avoid adding `unsafe` for convenience or mutability casting.
- **Rank independence**: handle up to `MAX_NDIM = 64` (never panic on `> 8` dims; use `Dims` / `Strides` or `Vec` / `MAX_NDIM`).
- **Return semantic `Error` variants** (`Error::ReadOnly` when writing read-only out, `Error::ShapeMismatch`, `Error::Singular`, `Error::TooManyDims`, etc.).
- **No NumPy / Python code anywhere** (`crates/numers` is 100% pure Rust).
- **Tests**: include thorough `#[cfg(test)] mod tests` inside each of your 4 files covering:
  - C-order and F-order layouts, non-contiguous strided inputs/slices, zero-copy views (`shares_storage`), 0-d and empty arrays, mixed dtypes (`f32` vs `f64`, `i32` promotion, `c64`/`c128`), error paths (`ReadOnly`, `ShapeMismatch`, `Singular`), and high-rank (>8D) inputs where applicable (e.g., batched `matmul` on 10D arrays, `fftshift` on 10D).

---

## 4. Verification Gates Before Handing Back Branch

Run all commands from the repo root:

```sh
# 1. Formatting
cargo fmt -p numers --check

# 2. Strict lints (0 warnings allowed)
CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 CARGO_BUILD_JOBS=4 \
  cargo clippy -p numers --lib --release -- -D warnings

# 3. Unit tests (fast inner loop)
CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 CARGO_BUILD_JOBS=4 \
  cargo test -p numers --release --lib -- --skip _f32_is_within_one_ulp

# 4. Full unit tests + doc tests + Phase A foundation integration tests
CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 CARGO_BUILD_JOBS=4 \
  cargo test -p numers --release --lib --test print --test npy --test dtype_rules

CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 CARGO_BUILD_JOBS=4 \
  cargo test -p numers --release --doc
```

When everything is green, commit cleanly on `v2/phase-b-friend` and hand the branch/PR back to merge into `v2/clean-core`.
