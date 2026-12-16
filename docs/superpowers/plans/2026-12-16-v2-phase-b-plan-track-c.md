# `numers` v2 Phase B Plan — Track C (Full NumPy Parity Extras & Pure-Rust I/O)

Self-contained execution brief for the Track C agent implementing the missing NumPy modules, full I/O (including `.npz` + text/binary formats), polynomials, testing assertions, formatting helpers, and compatibility documentation on top of the Phase A foundation.

---

## 0. Mandatory Interaction & Worktree Rules

### Rule 1: Ask the User Whenever Anything Is Unclear
**NEVER silently guess, assume, or work around an ambiguity.** Whenever something is unclear, underspecified, or involves an architectural or dependency choice, **stop and ask the user directly** (using plain questions or `ask_question`).

Concrete examples where you **MUST ask the user before proceeding**:
- Adding any new crate to `crates/numers/Cargo.toml` (for example, `miniz_oxide` / `flate2` / `crc32fast` for ZIP/deflate in `.npz` vs. writing a small pure-Rust reader/writer, or `half` for `float16`).
- Modifying any Phase A foundation file (`dtype.rs`, `array.rs`, `error.rs`, `layout.rs`, `scalar.rs`) — e.g. if you want to add new `DType` variants (`F16`, `Str`, `DateTime64`, `Structured`) or new `Error` variants.
- Edge-case semantics where NumPy itself has quirks/bugs (e.g. legacy `genfromtxt` byte-vs-str handling, NaN/Inf parsing quirks, whether to match NumPy verbatim or adopt a cleaner rule in `COMPATIBILITY.md`).
- Touching `io.rs` directly vs keeping new I/O files (`io_npz.rs`, `io_text.rs`, `io_binary.rs`) beside it.

### Rule 2: Isolated Git Worktree Only
Always work in a **dedicated git worktree** branched from `v2/clean-core`. Never edit files directly in the main workspace checkout, never run `maturin develop`, and never push to a remote unless explicitly asked:

```sh
git fetch origin
git worktree add ../numers-track-c -b v2/phase-b-track-c v2/clean-core
cd ../numers-track-c
git log -1 --oneline
```

---

## 1. Architecture Boundary: Rust (~95%) vs. Python (~5%)

All compute-heavy, allocation-heavy, compression, file-I/O, and parsing work stays **100% in pure Rust (`crates/numers`)** — no GIL, no NumPy dependency, maximum speed and safety:
- **Pure Rust (`crates/numers`)**:
  - `.npy` / `.npz` archive reading, writing, and DEFLATE compression (`savez`, `savez_compressed`, `load`);
  - Text parsing and serialization (`loadtxt`, `savetxt`, `fromstring`, `genfromtxt`);
  - Binary buffer/file I/O (`frombuffer`, `fromfile`, `tofile`);
  - Polynomial algebra & orthogonal bases (`polyval`, `polyfit`, `roots`, `polyadd`/`mul`/`div`/`der`/`int`, Chebyshev/Legendre/Laguerre/Hermite);
  - Array assertion/comparison engine (`assert_array_equal`, `assert_allclose`, `assert_array_less`, `assert_almost_equal`, `assert_approx_equal`, `assert_array_max_ulp`) with rich diff reports;
  - Formatting & scalar/array classification (`base_repr`, `binary_repr`, `format_float_positional`, `format_float_scientific`, `fix`, `isfortran`, `isscalar`, `isdtype`, `issubdtype`);
  - Future-wave types (see Wave C6 below — only after user approval).
- **Thin Python (`python/numers/`, wired later in Phase C)**:
  - Keep **only** thin wrappers in Python for APIs that inherently accept arbitrary user Python callables or Python context syntax (`vectorize`, `frompyfunc`, `apply_along_axis`, `apply_over_axes`, `fromfunction`, `fromiter`, `with errstate(...)`, `with printoptions(...)`). Do not edit `python/numers/*` or `crates/numers-py/*` during Track C; provide clean Rust building blocks where helpful (e.g. `piecewise`/index/iteration helpers).

---

## 2. Prioritized Scope (Everything Missing from NumPy)

### Wave C1 — Full Pure-Rust I/O
*(Keep `crates/numers/src/io.rs` untouched to guarantee zero conflicts; create new modules alongside it — ask the user if you want to convert `io.rs` into an `io/` directory instead.)*

1. **`crates/numers/src/io_npz.rs`** (using `crate::io::{read_npy, write_npy}`):
   - Uncompressed `.npz` writer (`savez`) and reader (`load_npz`, `list_npz`) using standard ZIP format (local file headers, central directory, EOCD, CRC32 validation, ZIP64 for >4 GiB entries).
   - Compressed `.npz` writer (`savez_compressed`) and reader supporting DEFLATE method 8 (**ask user first before adding `flate2` / `miniz_oxide` / `crc32fast` vs zero-dep pure-Rust**).
   - Random-access entry lookup by array name (`arr_0`, `arr_1`, or explicit keys).
2. **`crates/numers/src/io_text.rs`**:
   - `loadtxt`: configurable `delimiter`, `comments`, `skiprows`, `max_rows`, `usecols`, `ndmin`, `unpack`, `dtype`, `encoding`, `converters`-style error handling, whitespace vs fixed-delimiter splitting, fast Rust numeric parsing.
   - `savetxt`: `fmt` (Python/printf-style `%f`, `%.6e`, `%d`, per-column formats), `delimiter`, `newline`, `header`, `footer`, `comments`, 1D & 2D `Array`s.
   - `fromstring`: whitespace/sep delimited numeric parsing into 1D `Array`.
   - `genfromtxt` core: missing value tokens (`""`, `"NA"`, custom strings) -> `filling_values` or `NaN` defaults, `names` / column selection basics (**ask user about structured header columns before Phase C**).
3. **`crates/numers/src/io_binary.rs`**:
   - `frombuffer(bytes, dtype, count, offset)`: reads raw bytes (zero-copy `Storage::foreign` for immutable owned buffers when possible, or validated copy).
   - `fromfile(reader, dtype, count, sep, offset)`: both binary mode (`sep == ""`) and text mode (`sep != ""`).
   - `tofile(writer, array, sep, format)`: binary C-order dump and text-delimited dump.

### Wave C2 — Polynomials (`crates/numers/src/poly.rs`)
- Legacy `numpy.poly*` API on `Array`:
  - `poly(roots_or_square_matrix)`
  - `roots(coeffs)` (using companion matrix + `kernels::linalg_extra::eigvals`)
  - `polyval(coeffs, x)` (Horner's scheme preserving broadcasting)
  - `polyfit(x, y, deg, rcond, full, w, cov)` (Vandermonde matrix + `kernels::decompose::lstsq` + covariance scaling)
  - `polyadd`, `polysub`, `polymul`, `polydiv`, `polyder`, `polyint`
- Clean modern `numpy.polynomial` core helpers (`Polynomial`, `Chebyshev`, `Legendre`, `Laguerre`, `Hermite` evaluation/addition/differentiation/fitting).

### Wave C3 — Testing & Comparison Engine (`crates/numers/src/testing.rs`)
- Structured `AssertionDiff` error type reporting mismatched index/count/percentage, max absolute difference, max relative difference, and NaN/Inf mismatch positions:
  - `assert_array_equal(actual, desired, strict)`
  - `assert_allclose(actual, desired, rtol, atol, equal_nan, strict)`
  - `assert_almost_equal(actual, desired, decimal)`
  - `assert_approx_equal(actual, desired, significant)`
  - `assert_array_less(x, y, strict)`
  - `assert_array_max_ulp(a, b, maxulp, dtype)` (integer ULP distance comparison for `f32`/`f64`)

### Wave C4 — Formatting, Classification & Utility Helpers (`crates/numers/src/misc.rs`)
- `base_repr(number, base, padding)` and `binary_repr(number, width)`
- `format_float_positional(...)` and `format_float_scientific(...)` (building cleanly on `crate::print` Dragon4/shortest-roundtrip formatter)
- `fix(x, out=None)` (round toward zero)
- `isfortran(a: &Array) -> bool`, `isscalar`, `isdtype(dtype, kind_or_category)`, `issubdtype(d1, d2)`
- Clean Rust building blocks for Phase C's callable wrappers (`fromiter` chunked typed collector, `apply_along_axis` slice iteration/assembly helpers).

### Wave C5 — Compatibility Specification (`COMPATIBILITY.md`)
- Document in repo root `COMPATIBILITY.md`:
  - Implemented NumPy 2.x behavior & module coverage;
  - Intentional clean architectural differences from NumPy (unified `int64` instead of `long`/`long long`, no `numpy.matrix`, no `legacy='1.13'` printoptions, 64D hybrid `Layout`, pure-Rust thread-local `ErrState`/`PrintOptions`, NumPy bugs fixed cleanly if any).

### Wave C6 — Missing Non-Numeric DTypes & Masked Arrays (**Ask User Before Starting!**)
Do **NOT** implement Wave C6 until Waves C1–C5 are verified and you explicitly confirm design choices with the user (especially `DType` enum changes):
- `F16` (`float16`, IEEE 754 binary16),
- `Str` / `Bytes` (`numpy.strings` / `char`),
- `DateTime64` / `TimeDelta64` (`isnat`, unit scaling, `busday_count`, `busday_offset`, `is_busday`),
- `Structured` / compound field dtypes,
- `MaskedArray` (`numpy.ma` pure-Rust module).

---

## 3. File Ownership & Non-Conflict Contract

### Files You Own
- Brand-new modules in `crates/numers/src/`:
  - `crates/numers/src/io_npz.rs`
  - `crates/numers/src/io_text.rs`
  - `crates/numers/src/io_binary.rs`
  - `crates/numers/src/poly.rs`
  - `crates/numers/src/testing.rs`
  - `crates/numers/src/misc.rs`
- Unit tests (`#[cfg(test)] mod tests`) inside each new file, plus integration tests matching `crates/numers/tests/track_c_*.rs`.
- `COMPATIBILITY.md` at repository root.
- **Minimal touch in `crates/numers/src/lib.rs`**: add **only** `pub mod io_npz; pub mod io_text; pub mod io_binary; pub mod poly; pub mod testing; pub mod misc;`.

### Forbidden Files (Owned by Track A / Track B — DO NOT MODIFY without asking user)
- Foundation: `array.rs`, `layout.rs`, `dtype.rs`, `scalar.rs`, `storage.rs`, `error.rs`, `err_state.rs`, `print.rs`, `io.rs`, `kernels/*`
- Track A domain modules: `ufunc.rs`, `reduce.rs`, `reductions.rs`, `shape.rs`, `index.rs`, `sort.rs`, `create.rs`, `manip.rs`, `math_fn.rs`, `*_dyn.rs`
- Track B domain modules: `complex.rs`, `fft.rs`, `linalg.rs`, `random.rs`
- Python layer: `crates/numers-py/*`, `python/*`

---

## 4. Code Quality & `unsafe` Policy

- **Zero unnecessary `unsafe`**: enforce `#![forbid(unsafe_code)]` at the top of `io_npz.rs`, `io_text.rs`, `poly.rs`, `testing.rs`, and `misc.rs` unless a specific `unsafe` optimization is approved by the user. Build solely on safe `crate::Array`, `crate::Scalar`, `crate::DType`, `crate::Layout`, and `crate::io::{read_npy, write_npy}` APIs.
- Support arbitrary ranks up to `MAX_NDIM = 64`.
- Return semantic `Error` variants (`Error::Io`, `Error::ShapeMismatch`, `Error::IncompatibleDType`, `Error::InvalidValue`, etc.).
- No NumPy or Python imports anywhere in `crates/numers`.

---

## 5. Verification Gates

Run all gates inside your `../numers-track-c` worktree before reporting completion:

```sh
cargo fmt -p numers --check
CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 CARGO_BUILD_JOBS=4 \
  cargo clippy -p numers --lib --release -- -D warnings
CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 CARGO_BUILD_JOBS=4 \
  cargo test -p numers --release --lib -- --skip _f32_is_within_one_ulp
CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 CARGO_BUILD_JOBS=4 \
  cargo test -p numers --release --tests track_c_
```

Report branch name (`v2/phase-b-track-c`), commit hashes, exact test results, and any open questions for the user (especially before Wave C6).
