# Етап 1b: редукції, створення, форма. Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:executing-plans.

**Goal:** `sum prod max min mean std var any all argmax argmin` (з `axis`, `keepdims`), `where` і `clip` рахує Rust; у Rust API з'являються створення, зрізи, зміна форми, склеювання.

**Architecture:** Одне ядро `fold` у `reduce.rs`: обхід `walk` з кроком 0 по згорнутих осях, у ряді та сама попарна сума, що в NumPy (блоки по 128, 8 накопичувачів), тож для суцільних масивів результат збігається до біта. У Python: C-методи на `Array` (`a.sum()`, туди ж приходить `np.sum(a)`) і `reduce` у `__array_ufunc__` (`np.add.reduce(a)`). `None` = рахує NumPy.

**Spec:** `docs/superpowers/specs/2026-12-14-numers-design.md`

## Global Constraints

- Тип і значення як у NumPy: `sum` цілих дає int64/uint64, `mean` цілих float64, `mean` float32 = `float32(sum32 / n)`; без `axis` результат скаляр NumPy.
- NumPy рахує: `out=`, `where=`, `initial=`, чужий `dtype=`, порожні для max/mean/std, 0-d, помилкові `axis`, переповнення (щоб попередити).
- **У Python лишається NumPy** для `zeros empty reshape transpose a[1:]`: там немає обчислень, лише виділення пам'яті й метадані. У Rust API вони наші.

## Review Focus

- NaN у `max`/`argmax` (перший NaN), `-0.0` у `sum`, порожні `sum/prod/any/all`.
- `axis=-1`, `axis=(0, 2)`, `axis=()`, `axis=5`, `axis=(0, 0)`, `axis=np.int64(1)`, `axis=True`.
- `int8.sum()` не переповнюється; `float32.mean()` мільйонів елементів; `std` великих майже однакових чисел.
- `where(c, int8, 300)`, `where(c, a, 1.5)`; `clip` з `None`, NaN, `lo > hi`.
- F-порядок, від'ємні кроки, довжина 1.

## Tasks

- [x] 1. Ядро: `reduce.rs` (`fold`, `arg`), публічні методи `sum()`, `sum_axis(0)` …; тести.
- [x] 2. Ядро: `create.rs` (`ones full arange linspace eye`), `shape.rs` (`s![]`, `slice permute broadcast_to reshape concatenate stack assign`), `where_`, `clip`; тести.
- [x] 3. Python: `reduce.rs` (методи + `.reduce`), `where`, `clip`.
- [x] 4. Тести проти NumPy, бенчмарк, набір NumPy, усі Python, коміт.
