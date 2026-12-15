# Етап 0: каркас, який уже працює. Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:executing-plans. Steps use checkbox syntax.

**Goal:** `import numers as np` повністю працює, а `a + b` проходить увесь шлях через Rust.

**Architecture:** Чисте ядро `crates/numers`. `crates/numers-py` створює через C API підклас `numpy.ndarray` (`Array`) зі своїм слотом `nb_add` (згодом: усі оператори). Усе неперенесене бере `__getattr__` з NumPy; щойно створений NumPy масив (єдине посилання) на місці стає `Array`.

**Tech Stack:** Rust stable, PyO3 0.30 + numpy 0.30 (`abi3-py312`), maturin, pytest, hypothesis.

**Spec:** `docs/superpowers/specs/2026-12-14-numers-design.md`

## Global Constraints

- `crates/numers` не залежить від Python чи NumPy; до 8 вимірів.
- `numers.ndarray is numpy.ndarray`; скаляри, dtype, порядок пам'яті й попередження точно як у NumPy.
- Непідтримане (dtype, змішані типи, >8 вимірів, чужий порядок байтів, невирівняні дані) виконує NumPy.
- Еталон: лише pip-NumPy з `.venv`.

## Review Focus

- `f(..., out=o) is o` та `np.asarray(a) is a`: зберегти тотожність об'єктів.
- `np.zeros(3).resize(5)`: масив має володіти пам'яттю.
- Переповнення й `errstate(all="raise")` в `a + b`: ті самі попередження й винятки.
- `arr + Series`, `arr + MaskedArray`: має перемагати чужий тип.
- `pickle`, `deepcopy`, `repr` масивів і `pickle` самих функцій (`np.mean` у multiprocessing).

## Task 1: Rust-ядро

**Files:** `Cargo.toml`, `crates/numers/{Cargo.toml,src/lib.rs,src/array.rs,src/ops.rs}`

**Produces:**
```rust
pub const MAX_NDIM: usize = 8;
pub enum Error { TooManyDims(usize), ShapeMismatch, LengthMismatch { .. } }
pub struct Array<T>;        // from_vec(Vec<T>, &[usize]) -> Result, zeros, shape, as_slice, into_vec, view, view_mut
pub struct View<'a, T>;     // unsafe from_raw_parts(ptr, &[usize], &[isize]) -> Result, shape, get, t
pub struct ViewMut<'a, T>;  // unsafe from_raw_parts_mut(ptr, &[usize], &[isize]) -> Result
pub trait Element;          // bool, i8..i64, u8..u64, f32, f64; fn add(self, Self) -> Self
pub fn add<T: Element>(a: &View<T>, b: &View<T>) -> Result<Array<T>>;
pub fn add_into<T: Element>(a: &View<T>, b: &View<T>, out: &mut ViewMut<T>) -> Result<()>;
```

- [x] Тести: broadcasting `[2,3]+[3]`, `[2,1]+[1,3]`, транспонований вхід, порожній масив, несумісні форми, цілі з переповненням, `bool` як «або», оператор `&a + &b`.
- [x] `cargo test -p numers` падає, реалізація, проходить. Commit.

## Task 2: Python-пакет

**Files:** `crates/numers-py/{Cargo.toml,src/lib.rs}`, `pyproject.toml`, `python/numers/__init__.py`, `tests/{functions,test_oracle,test_compat}.py`

**Consumes:** `numers::{View, ViewMut, add_into}`. **Produces:** `numers.Array`, `numers._numers.Function(fn, module)`.

- [x] `test_oracle.py`: hypothesis порівнює `a + b` з NumPy: значення, dtype, тип, кроки, попередження.
- [x] `test_compat.py`: усі пункти Review Focus, підмодулі, pandas/scipy/matplotlib/sklearn.
- [x] Падають, реалізація, проходять. Commit.

## Task 3: Вимірювання

**Files:** `bench/run.py`, `tests/numpy_suite.py`

- [x] `numpy_suite.py`: запускає власні тести NumPy з `numers` замість `numpy` і показує лише **нові** падіння проти чистого NumPy.
- [x] `bench/run.py`: `a + b` на 3, 1 тис., 1 млн, 10 млн і накладні витрати неперенесених функцій.
- [x] Показати цифри користувачеві. Commit.
