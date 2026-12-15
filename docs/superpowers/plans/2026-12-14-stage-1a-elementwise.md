# Етап 1a: поелементні операції. Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:executing-plans.

**Goal:** Арифметика, порівняння, біти, логіка й математичні функції рахуються в Rust: оператори, `+=`, `np.sqrt(a)`, `np.add(a, b, out=c)`.

**Architecture:** `np.sqrt` лишається справжньою `numpy.ufunc`; `Array.__array_ufunc__` перехоплює виклик. Оператори й ufunc ідуть через одну функцію `ufunc::call(op, args, out)`. Вона зводить типи за NEP 50, вибирає цикл і створює результат. `None` означає «нехай рахує NumPy».

**Spec:** `docs/superpowers/specs/2026-12-14-numers-design.md`

## Global Constraints

- Результат, dtype, тип, порядок пам'яті й попередження як у NumPy; `+ - * / sqrt` точно, математичні функції ≤ 4 ULP.
- `float16`, комплексні, `longdouble`, `where=`, `dtype=`, `.reduce` виконує NumPy.
- `crates/numers` без залежностей. Швидкість не блокує; повільніше записуємо.

## Review Focus

- `a += a[::-1]`, `np.add(a[1:], a[:-1], out=a[1:])`: перекриття пам'яті.
- `int / 0`, `int // 0`, `INT_MIN // -1`, `int ** -1`: ті самі попередження й помилки.
- `u8 + 300`, `i8 + u8`, `i64 + u64`, `i64 == u64`: зведення типів.
- `a ** 2`, `a ** 0.5` для `-inf` і `-0.0`: NumPy рахує їх не через pow.
- Чужі класи з `__array_ufunc__` поруч із нашим масивом.

## Tasks

- [x] 1. Ядро: `element.rs` (операції над одним числом), `walk.rs` (обхід пам'яті), `ops.rs` (публічний API, оператори зі скалярами, `+=`). `cargo test`.
- [x] 2. Прив'язка: `operand.rs` (аргументи, зведення типів), `ufunc.rs` (вибір циклу, `__array_ufunc__`), `ops.rs` (слоти).
- [x] 3. Таблиця `tests/functions.py`, тести проти NumPy зі змішаними типами, `out=`, перекриттям.
- [x] 4. Бенчмарк, набір тестів NumPy, усі Python.
