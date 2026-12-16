# Changelog

All notable changes to this project are listed here.
The format is [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.1.7] - 2026-12-16

### Added

- Every public NumPy function that is not legacy now runs in Rust: 432 in all, from math
  ufuncs, NaN reductions, array creation, shapes, joins and splits, indexing and casting,
  statistics and sets, to linalg, complex numbers, FFT and `random.default_rng`
  ([#10](https://github.com/partum55/numers/pull/10)–[#19](https://github.com/partum55/numers/pull/19)).

### Fixed

- The Windows wheel builds again: `ldexp` and `frexp` on float32 no longer need `ldexpf`
  and `frexpf`, which MSVC does not export.
- `copy`, `astype` and `asarray` keep Fortran order where NumPy does, so `median`,
  `count_nonzero` and stable `sort` give arrays in the same order as NumPy again.
- `ptp` of floats with NaN runs in Rust instead of going back to NumPy.
- `gradient` with coordinates no longer warns about an overflow that did not happen.
- `einsum`, `kron`, `tensordot` and other linalg functions no longer crash on large
  inputs: they made their result while the GIL was released.
- On Windows, `numpy.int32` arrays (C `long` there) run in Rust next to other types,
  and `frexp` and `spacing` of inf and NaN give what NumPy gives there.

## [0.1.6] - 2026-12-15

### Changed

- Elementwise math runs on threads from 128K elements, and the benchmarks and README
  show it ([#2](https://github.com/partum55/numers/pull/2), [#3](https://github.com/partum55/numers/pull/3)).

## [0.1.5] - 2026-12-15

### Added

- Logo, benchmark charts and a benchmark anyone can rerun ([#1](https://github.com/partum55/numers/pull/1)).

## [0.1.0] - 2026-12-15

### Added

- First release on PyPI and crates.io.

[Unreleased]: https://github.com/partum55/numers/compare/v0.1.7...HEAD
[0.1.7]: https://github.com/partum55/numers/compare/v0.1.6...v0.1.7
[0.1.6]: https://github.com/partum55/numers/compare/v0.1.5...v0.1.6
[0.1.5]: https://github.com/partum55/numers/compare/v0.1.0...v0.1.5
[0.1.0]: https://github.com/partum55/numers/releases/tag/v0.1.0
