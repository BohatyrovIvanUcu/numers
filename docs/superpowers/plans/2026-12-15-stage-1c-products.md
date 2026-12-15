# Етап 1c: добутки. Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:executing-plans.

**Goal:** `a @ b`, `np.matmul dot inner outer vdot cross`, `np.linalg.norm`, `a.dot(b)` рахує Rust; у Rust API `matmul vdot outer cross a.norm()`.

**Architecture:** Великі матриці дробових чисел множить крейт `matrixmultiply`. Усе інше (цілі, малі матриці, вектори) рахує наявний `fold` по формі `[m, k, n]`. `None` = рахує NumPy.

**Spec:** `docs/superpowers/specs/2026-12-14-numers-design.md`

## Global Constraints

- `matrixmultiply`, а не `faer`: та сама швидкість (512x512: 4,98 мс, `gemm` із faer 4,96, OpenBLAS 5,11 на одному потоці), але одна залежність. `faer` прийде на етапі 3.
- Один потік. NumPy від 128x128 бере кілька потоків і там у 2,5-3 рази швидший: етап 4.
- Цілі й bool збігаються з NumPy точно. Дробові ні: OpenBLAS на різних процесорах теж дає різні останні біти. Межа: `k * eps * |a| @ |b|`.
- Тип, форма, порядок пам'яті, скаляр чи масив, попередження точно. Якщо щось переповнилося, NumPy повторює обчислення й попереджає сам.

## Review Focus

- `inf`, `nan`, розміри не кратні 4 і 8: `inf * 0` у доповненні не має давати зайвого попередження.
- `a @ a.T` точно симетрична.
- Порожні: `(2, 0) @ (0, 3)` це нулі. 1-D з обох боків дає скаляр.
- Від'ємні кроки, транспоновані, `broadcast_to`, стоси матриць; помилкові форми пояснює NumPy.

## Tasks

- [x] 1. Ядро: `linalg.rs`, тести, Miri.
- [x] 2. Python: `@`, `matmul`, `dot`, `inner`, `vdot`, `outer`, `a.dot`; тести проти NumPy.
- [x] 3. Python: `cross`, `norm`.
- [x] 4. Бенчмарк, набір NumPy, усі Python, підсумки.
