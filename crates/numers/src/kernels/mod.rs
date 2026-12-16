//! Private low-level numeric kernels and temporary typed-array support for Phase A.
#![allow(
    dead_code,
    unused_macros,
    clippy::result_large_err,
    clippy::wrong_self_convention
)]

pub(crate) mod complex;
pub(crate) mod create;
pub(crate) mod decompose;
pub(crate) mod element;
pub(crate) mod extra;
pub(crate) mod fft;
pub(crate) mod index;
pub(crate) mod linalg;
pub(crate) mod linalg_extra;
pub(crate) mod manip;
pub(crate) mod math;
pub(crate) mod ops;
pub(crate) mod par;
pub(crate) mod random;
pub(crate) mod random_dist;
pub(crate) mod reduce;
pub(crate) mod shape;
pub(crate) mod sort;
pub(crate) mod typed;
pub(crate) mod walk;
