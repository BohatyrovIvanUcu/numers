# `numers` v2 Clean Architecture (`v2/clean-core`)

Approved architecture for making `numers` an independent, architecturally clean NumPy replacement in Rust.

## 1. Core Architectural Decisions

1. **Single Data Model in `crates/numers`**:
   - One public array type: `numers::Array` (replacing both old `Array<T>`/`View<'a, T>` and `DynArray`).
   - Generic numeric loops (`fn<T>`) live privately inside `crates/numers/src/kernels/`.
   - `pub mod raw` is removed; zero-cost views, mixed-dtype promotion, `out=` writes, and `Opaque` buffer views operate directly on `Array`.

2. **Strict Separation from NumPy (`Zero Fallback`)**:
   - `crates/numers-py` has **no** `numpy` crate dependency, no `PY_ARRAY_API`, and no `PY_UFUNC_API`.
   - `python/numers/` has **no** top-level `import numpy` and no `__getattr__` proxy fallback into NumPy.
   - All exported Python APIs execute directly in `crates/numers`. Unsupported or invalid inputs raise clean Rust/Python exceptions derived from `numers::Error`.
   - Interop with NumPy, PyTorch, Pandas, and PIL happens solely at the boundary via standard protocols: PEP-3118 Buffer Protocol, `__array_interface__`, `__dlpack__` / `__dlpack_device__`, plus an optional lazy `.to_numpy()`.

3. **Python Type Hierarchy & Inline 0-d Scalars**:
   - `numers.ndarray` (alias `numers.Array`) inherits only from `object` and wraps `numers::Array`.
   - Array methods delegate 1-to-1 from `numers.ndarray` to `numers::Array` methods; free functions and submodules (`linalg`, `fft`, `random`) mirror `crates/numers` 1-to-1.
   - 0-d scalar hierarchy matching NumPy 2 (`generic` → `bool_`, `number` → `integer`/`signedinteger`/`unsignedinteger` and `inexact`/`floating`/`complexfloating`) backed by `Copy` inline `numers::Scalar` (zero heap/Arc allocation).

4. **Hybrid `Layout` (64D) & Extensible `DType`**:
   - `Layout` stores shape/strides inline on stack up to `INLINE_NDIM = 8` (zero heap allocations for 0D–8D) and spills cleanly to heap up to `MAX_NDIM = 64`.
   - `DType` covers `Bool`, `I8..I64`, `U8..U64`, `F32`, `F64`, `C64` (`Complex<f32>`), `C128` (`Complex<f64>`), and `Opaque { size, align }`, with `C64`/`C128` integrated into `ufunc` and `reduce`. Designed for clean future extension to `F16`, `Str`/`Bytes`, `DateTime64`/`TimeDelta64`, and `Structured`.

5. **Clean NumPy 2.x Semantics**:
   - Keep full NumPy 2.x API semantics (`axis`, `keepdims`, `dtype`, `out`, `where`, `casting`, `order='C'|'F'|'A'|'K'`, NEP-50 promotion, broadcasting).
   - Drop historical C-ABI artifacts: unify `int64` (`long`/`long long` distinction removed), drop `numpy.matrix` and `legacy='1.13'` printoptions, implement thread-local `ErrState` and `PrintOptions` natively in Rust, and document intentional differences in `COMPATIBILITY.md`.

6. **Migration Strategy (4 Phases on `v2/clean-core`)**:
   - **Phase A**: Clean foundation in `crates/numers` (`error`, `err_state`, `storage`, 64D hybrid `layout`, `dtype`, `scalar`, single `Array`, `print`, `io`, private `kernels/`).
   - **Phase B**: Consolidate all domain modules onto `Array` (`ufunc`, `reduce`, `shape`, `index` with boolean/fancy indexing, `sort`, `manip`, `create`, `math_fn`, `complex`, `linalg`, `fft`, `random`), integrate `C64`/`C128` and `ErrState`, remove all `*_dyn` suffixes.
   - **Phase C**: Rewrite `crates/numers-py` (~4–6k lines) as a thin proxy without `numpy` crate + clean `python/numers/`.
   - **Phase D**: Full verification (`cargo test`, `pytest`, standalone subprocess test with `numpy` blocked, interop tests) and `COMPATIBILITY.md`.

---

## 2. Target File Layout

### `crates/numers/src/`
- **Foundation**: `lib.rs`, `error.rs`, `err_state.rs`, `storage.rs`, `layout.rs`, `dtype.rs`, `scalar.rs`, `array.rs`, `print.rs`, `io.rs`
- **Domain Modules (all on `Array`)**: `ufunc.rs`, `reduce.rs`, `shape.rs`, `index.rs`, `sort.rs`, `manip.rs`, `create.rs`, `math_fn.rs`, `complex.rs`, `linalg.rs`, `fft.rs`, `random.rs`
- **Private Kernels (`kernels/`)**: `mod.rs`, `typed.rs`, `element.rs`, `walk.rs`, `par.rs`, `math.rs`, `ops.rs`, `reduce.rs`, `shape.rs`, `index.rs`, `sort.rs`, `manip.rs`, `create.rs`, `extra.rs`, `complex.rs`, `linalg.rs`, `linalg_extra.rs`, `decompose.rs`, `fft.rs`, `random.rs`, `random_dist.rs`

### `crates/numers-py/src/` (Phase C)
- **Core Proxy**: `lib.rs`, `error.rs`, `coerce.rs`, `py_dtype.rs`, `py_scalar.rs`, `py_array.rs`, `py_flags.rs`, `py_flatiter.rs`, `py_ufunc.rs`, `py_err.rs`, `py_print.rs`, `py_random.rs`
- **Thin Function Bindings**: `fn_create.rs`, `fn_shape.rs`, `fn_index.rs`, `fn_sort.rs`, `fn_manip.rs`, `fn_reduce.rs`, `fn_math.rs`, `fn_linalg.rs`, `fn_fft.rs`, `fn_io.rs`

### `python/numers/` (Phase C)
- `__init__.py` (~150–250 lines, zero `import numpy`) + submodules (`linalg`, `fft`, `random`).
