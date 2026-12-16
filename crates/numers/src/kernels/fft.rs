//! Pure Rust 1-D and N-D Fast Fourier Transforms, frequency grids, and shifts.
//!
//! Uses iterative radix-2 Cooley-Tukey for power-of-two lengths and Bluestein's
//! chirp-z algorithm for arbitrary non-power-of-two lengths (`O(N log N)`).

use std::f64::consts::PI;

use crate::kernels::complex::{Complex, ComplexFloat};
use crate::kernels::par;
use crate::kernels::typed::{Array, AsView};
use crate::{Error, MAX_NDIM, Result};

/// Minimum work units per worker before parallelizing FFT rows across threads.
const GRAIN: usize = 1 << 15;

/// Normalization mode matching NumPy's `norm` parameter.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Norm {
    /// No scaling on forward transform, `1 / n` on inverse.
    #[default]
    Backward,
    /// `1 / sqrt(n)` on both forward and inverse transforms.
    Ortho,
    /// `1 / n` on forward transform, no scaling on inverse.
    Forward,
}

impl Norm {
    #[inline]
    pub const fn swap(self) -> Self {
        match self {
            Norm::Backward => Norm::Forward,
            Norm::Ortho => Norm::Ortho,
            Norm::Forward => Norm::Backward,
        }
    }

    #[inline]
    fn scale<T: ComplexFloat>(self, n: usize, inverse: bool) -> T {
        let eff = if inverse { self.swap() } else { self };
        match eff {
            Norm::Backward => T::ONE,
            Norm::Ortho => T::from_f64_val(1.0 / (n as f64).sqrt()),
            Norm::Forward => T::from_f64_val(1.0 / (n as f64)),
        }
    }
}

enum PlanKind<T> {
    One,
    Radix2 {
        twiddles: Vec<Complex<T>>,
    },
    Bluestein {
        m: usize,
        chirp: Vec<Complex<T>>,
        b_fft: Vec<Complex<T>>,
        twiddles_m: Vec<Complex<T>>,
    },
}

struct Plan1d<T> {
    n: usize,
    kind: PlanKind<T>,
}

fn make_twiddles<T: ComplexFloat>(len: usize, inverse: bool) -> Vec<Complex<T>> {
    let half = len / 2;
    let sign = if inverse { 1.0 } else { -1.0 };
    let step = sign * 2.0 * PI / (len as f64);
    (0..half)
        .map(|k| {
            let (c, s) = T::cos_sin_f64(step * (k as f64));
            Complex::new(c, s)
        })
        .collect()
}

#[inline]
fn radix2_fft<T: ComplexFloat>(
    buf: &mut [Complex<T>],
    twiddles: &[Complex<T>],
    conj_twiddle: bool,
) {
    let n = buf.len();
    if n <= 1 {
        return;
    }
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            buf.swap(i, j);
        }
    }
    let mut len = 2usize;
    while len <= n {
        let half = len / 2;
        let step = n / len;
        for start in (0..n).step_by(len) {
            for k in 0..half {
                let mut w = twiddles[k * step];
                if conj_twiddle {
                    w = w.conj();
                }
                let u = buf[start + k];
                let v = buf[start + k + half] * w;
                buf[start + k] = u + v;
                buf[start + k + half] = u - v;
            }
        }
        len <<= 1;
    }
}

impl<T: ComplexFloat> Plan1d<T> {
    fn new(n: usize, inverse: bool) -> Self {
        let kind = if n <= 1 {
            PlanKind::One
        } else if n.is_power_of_two() {
            PlanKind::Radix2 {
                twiddles: make_twiddles(n, inverse),
            }
        } else {
            let m = (2 * n - 1).next_power_of_two();
            let sign = if inverse { 1.0 } else { -1.0 };
            let two_n = (2 * n) as u128;
            let chirp: Vec<Complex<T>> = (0..n)
                .map(|k| {
                    let k2 = ((k as u128 * k as u128) % two_n) as usize;
                    let angle = sign * PI * (k2 as f64) / (n as f64);
                    let (c, s) = T::cos_sin_f64(angle);
                    Complex::new(c, s)
                })
                .collect();
            let twiddles_m = make_twiddles(m, false);
            let mut b_fft = vec![Complex::zero(); m];
            b_fft[0] = chirp[0].conj();
            for k in 1..n {
                let c = chirp[k].conj();
                b_fft[k] = c;
                b_fft[m - k] = c;
            }
            radix2_fft(&mut b_fft, &twiddles_m, false);
            PlanKind::Bluestein {
                m,
                chirp,
                b_fft,
                twiddles_m,
            }
        };
        Self { n, kind }
    }

    #[inline]
    fn scratch_len(&self) -> usize {
        match &self.kind {
            PlanKind::Bluestein { m, .. } => *m,
            _ => 0,
        }
    }

    fn execute(&self, buf: &mut [Complex<T>], scratch: &mut [Complex<T>], scale: T) {
        match &self.kind {
            PlanKind::One => {
                if self.n == 1 {
                    buf[0] = buf[0] * scale;
                }
            }
            PlanKind::Radix2 { twiddles } => {
                radix2_fft(buf, twiddles, false);
                if scale != T::ONE {
                    for x in buf.iter_mut() {
                        *x = *x * scale;
                    }
                }
            }
            PlanKind::Bluestein {
                m,
                chirp,
                b_fft,
                twiddles_m,
            } => {
                let a = &mut scratch[..*m];
                for j in 0..self.n {
                    a[j] = buf[j] * chirp[j];
                }
                for slot in &mut a[self.n..*m] {
                    *slot = Complex::zero();
                }
                radix2_fft(a, twiddles_m, false);
                for j in 0..*m {
                    a[j] *= b_fft[j];
                }
                radix2_fft(a, twiddles_m, true);
                let inv_m_scale = T::from_f64_val(scale.to_f64_val() / (*m as f64));
                for k in 0..self.n {
                    let v = a[k] * chirp[k];
                    buf[k] = v * inv_m_scale;
                }
            }
        }
    }
}

struct RfftPlan<T> {
    n: usize,
    inner: Plan1d<T>,
    unpack_twiddles: Vec<Complex<T>>,
}

impl<T: ComplexFloat> RfftPlan<T> {
    fn new(n: usize) -> Self {
        if n > 1 && n.is_multiple_of(2) {
            let m = n / 2;
            let inner = Plan1d::new(m, false);
            let step = -PI / (m as f64);
            let unpack_twiddles = (1..m)
                .map(|k| {
                    let (c, s) = T::cos_sin_f64(step * (k as f64));
                    Complex::new(c, s)
                })
                .collect();
            Self {
                n,
                inner,
                unpack_twiddles,
            }
        } else {
            Self {
                n,
                inner: Plan1d::new(n, false),
                unpack_twiddles: Vec::new(),
            }
        }
    }

    fn execute_into(
        &self,
        real_in: &[T],
        complex_out: &mut [Complex<T>],
        buf: &mut [Complex<T>],
        scratch: &mut [Complex<T>],
        scale: T,
        conj_out: bool,
    ) {
        if self.n == 1 {
            complex_out[0] = Complex::new(real_in[0] * scale, T::ZERO);
            return;
        }
        if self.n.is_multiple_of(2) {
            let m = self.n / 2;
            let z = &mut buf[..m];
            for k in 0..m {
                z[k] = Complex::new(real_in[2 * k], real_in[2 * k + 1]);
            }
            self.inner.execute(z, scratch, T::ONE);
            let z0 = z[0];
            complex_out[0] = Complex::new((z0.re + z0.im) * scale, T::ZERO);
            complex_out[m] = Complex::new((z0.re - z0.im) * scale, T::ZERO);
            for k in 1..m {
                let zk = z[k];
                let zmk_conj = z[m - k].conj();
                let even = Complex::new(
                    (zk.re + zmk_conj.re) * T::HALF,
                    (zk.im + zmk_conj.im) * T::HALF,
                );
                let diff = zk - zmk_conj;
                let odd_term = Complex::new(diff.im * T::HALF, -diff.re * T::HALF);
                let val = (even + self.unpack_twiddles[k - 1] * odd_term) * scale;
                complex_out[k] = if conj_out { val.conj() } else { val };
            }
        } else {
            let z = &mut buf[..self.n];
            for k in 0..self.n {
                z[k] = Complex::new(real_in[k], T::ZERO);
            }
            self.inner.execute(z, scratch, scale);
            let out_len = self.n / 2 + 1;
            if conj_out {
                for (dst, &src) in complex_out[..out_len].iter_mut().zip(&z[..out_len]) {
                    *dst = src.conj();
                }
            } else {
                complex_out[..out_len].copy_from_slice(&z[..out_len]);
            }
        }
    }
}

#[inline]
fn row_offsets(
    row_idx: usize,
    shape: &[usize],
    axis: usize,
    in_strides: &[isize],
    out_strides: &[isize],
) -> (isize, isize) {
    let mut rem = row_idx;
    let mut in_off = 0isize;
    let mut out_off = 0isize;
    for d in (0..shape.len()).rev() {
        if d == axis {
            continue;
        }
        let dim = shape[d];
        let idx = (rem % dim) as isize;
        rem /= dim;
        in_off += idx * in_strides[d];
        out_off += idx * out_strides[d];
    }
    (in_off, out_off)
}

/// Computes 1-D complex-to-complex FFT or IFFT along `axis` (`n >= 1`).
///
/// # Safety
/// Input and output pointers/strides must be valid for `in_shape` and `out_shape`, with
/// `out_shape[axis] == n` and matching sizes on all other axes.
#[allow(clippy::too_many_arguments)]
pub unsafe fn fft_1d_c2c_raw<T: ComplexFloat>(
    in_shape: &[usize],
    in_ptr: *const Complex<T>,
    in_strides: &[isize],
    out_shape: &[usize],
    out_ptr: *mut Complex<T>,
    out_strides: &[isize],
    axis: usize,
    n: usize,
    inverse: bool,
    norm: Norm,
) {
    debug_assert!(n >= 1);
    let plan = Plan1d::<T>::new(n, inverse);
    let scale = norm.scale::<T>(n, inverse);
    let in_len = in_shape[axis];
    let copy_len = in_len.min(n);
    let sa = in_strides[axis];
    let so = out_strides[axis];
    let in_addr = in_ptr as usize;
    let out_addr = out_ptr as usize;

    let work = n * (n.ilog2() as usize + 1);
    if out_shape.contains(&0) {
        return;
    }
    let total_elems: usize = out_shape.iter().product();
    let outer_count = total_elems / n;
    let grain = (GRAIN / work.max(1)).max(1);
    let scratch_len = plan.scratch_len();

    // SAFETY: each `row_idx` reads one row of `in` and writes a disjoint row of `out`.
    unsafe {
        par::pieces(outer_count, grain, |from, to| {
            let mut buf = vec![Complex::<T>::zero(); n];
            let mut scratch = vec![Complex::<T>::zero(); scratch_len];
            let in_base = in_addr as *const Complex<T>;
            let out_base = out_addr as *mut Complex<T>;
            for row_idx in from..to {
                let (in_off, out_off) =
                    row_offsets(row_idx, out_shape, axis, in_strides, out_strides);
                let src = in_base.offset(in_off);
                let dst = out_base.offset(out_off);
                for (i, slot) in buf[..copy_len].iter_mut().enumerate() {
                    *slot = *src.offset(i as isize * sa);
                }
                for slot in &mut buf[copy_len..n] {
                    *slot = Complex::zero();
                }
                plan.execute(&mut buf, &mut scratch, scale);
                for (i, &val) in buf.iter().enumerate() {
                    dst.offset(i as isize * so).write(val);
                }
            }
        });
    }
}

/// Computes 1-D real-to-complex FFT or IFFT along `axis` (`n >= 1`).
///
/// # Safety
/// Same requirements as [`fft_1d_c2c_raw`].
#[allow(clippy::too_many_arguments)]
pub unsafe fn fft_1d_r2c_raw<T: ComplexFloat>(
    in_shape: &[usize],
    in_ptr: *const T,
    in_strides: &[isize],
    out_shape: &[usize],
    out_ptr: *mut Complex<T>,
    out_strides: &[isize],
    axis: usize,
    n: usize,
    inverse: bool,
    norm: Norm,
) {
    debug_assert!(n >= 1);
    let plan = Plan1d::<T>::new(n, inverse);
    let scale = norm.scale::<T>(n, inverse);
    let in_len = in_shape[axis];
    let copy_len = in_len.min(n);
    let sa = in_strides[axis];
    let so = out_strides[axis];
    let in_addr = in_ptr as usize;
    let out_addr = out_ptr as usize;

    if out_shape.contains(&0) {
        return;
    }
    let total_elems: usize = out_shape.iter().product();
    let outer_count = total_elems / n;
    let work = n * (n.ilog2() as usize + 1);
    let grain = (GRAIN / work.max(1)).max(1);
    let scratch_len = plan.scratch_len();

    unsafe {
        par::pieces(outer_count, grain, |from, to| {
            let mut buf = vec![Complex::<T>::zero(); n];
            let mut scratch = vec![Complex::<T>::zero(); scratch_len];
            let in_base = in_addr as *const T;
            let out_base = out_addr as *mut Complex<T>;
            for row_idx in from..to {
                let (in_off, out_off) =
                    row_offsets(row_idx, out_shape, axis, in_strides, out_strides);
                let src = in_base.offset(in_off);
                let dst = out_base.offset(out_off);
                for (i, slot) in buf[..copy_len].iter_mut().enumerate() {
                    *slot = Complex::new(*src.offset(i as isize * sa), T::ZERO);
                }
                for slot in &mut buf[copy_len..n] {
                    *slot = Complex::zero();
                }
                plan.execute(&mut buf, &mut scratch, scale);
                for (i, &val) in buf.iter().enumerate() {
                    dst.offset(i as isize * so).write(val);
                }
            }
        });
    }
}

/// Computes 1-D `rfft` (or `ihfft` when `conj_out` is `true`) along `axis` (`n >= 1`).
///
/// # Safety
/// `out_shape[axis]` must equal `n / 2 + 1`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn rfft_1d_raw<T: ComplexFloat>(
    in_shape: &[usize],
    in_ptr: *const T,
    in_strides: &[isize],
    out_shape: &[usize],
    out_ptr: *mut Complex<T>,
    out_strides: &[isize],
    axis: usize,
    n: usize,
    norm: Norm,
    conj_out: bool,
) {
    debug_assert!(n >= 1);
    let plan = RfftPlan::<T>::new(n);
    let scale = norm.scale::<T>(n, false);
    let in_len = in_shape[axis];
    let copy_len = in_len.min(n);
    let out_len = n / 2 + 1;
    let sa = in_strides[axis];
    let so = out_strides[axis];
    let in_addr = in_ptr as usize;
    let out_addr = out_ptr as usize;

    if out_shape.contains(&0) {
        return;
    }
    let total_elems: usize = out_shape.iter().product();
    let outer_count = total_elems / out_len;
    let work = n * (n.ilog2() as usize + 1);
    let grain = (GRAIN / work.max(1)).max(1);
    let buf_len = if n > 1 && n.is_multiple_of(2) {
        n / 2
    } else {
        n
    };
    let scratch_len = plan.inner.scratch_len();

    unsafe {
        par::pieces(outer_count, grain, |from, to| {
            let mut real_buf = vec![T::ZERO; n];
            let mut complex_out = vec![Complex::<T>::zero(); out_len];
            let mut buf = vec![Complex::<T>::zero(); buf_len];
            let mut scratch = vec![Complex::<T>::zero(); scratch_len];
            let in_base = in_addr as *const T;
            let out_base = out_addr as *mut Complex<T>;
            for row_idx in from..to {
                let (in_off, out_off) =
                    row_offsets(row_idx, out_shape, axis, in_strides, out_strides);
                let src = in_base.offset(in_off);
                let dst = out_base.offset(out_off);
                for (i, slot) in real_buf[..copy_len].iter_mut().enumerate() {
                    *slot = *src.offset(i as isize * sa);
                }
                real_buf[copy_len..n].fill(T::ZERO);
                plan.execute_into(
                    &real_buf,
                    &mut complex_out,
                    &mut buf,
                    &mut scratch,
                    scale,
                    conj_out,
                );
                for (i, &val) in complex_out.iter().enumerate() {
                    dst.offset(i as isize * so).write(val);
                }
            }
        });
    }
}

#[inline]
fn fill_hermitian_buf<T: ComplexFloat>(
    buf: &mut [Complex<T>],
    n: usize,
    in_len: usize,
    conj_in: bool,
    mut read: impl FnMut(usize) -> Complex<T>,
) {
    if n == 1 {
        buf[0] = Complex::new(read(0).re, T::ZERO);
        return;
    }
    let half = n / 2;
    let copy_len = in_len.min(half + 1);
    for slot in &mut buf[..n] {
        *slot = Complex::zero();
    }
    buf[0] = Complex::new(read(0).re, T::ZERO);
    for k in 1..copy_len {
        let mut v = read(k);
        if conj_in {
            v = v.conj();
        }
        if n.is_multiple_of(2) && k == half {
            buf[half] = Complex::new(v.re, T::ZERO);
        } else {
            buf[k] = v;
            buf[n - k] = v.conj();
        }
    }
}

/// Computes 1-D `irfft` (or `hfft` when `conj_in` is `true`) from complex input along `axis`.
///
/// # Safety
/// `out_shape[axis]` must equal `n` (`n >= 1`) and `in_shape[axis] >= 1`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn irfft_1d_c2r_raw<T: ComplexFloat>(
    in_shape: &[usize],
    in_ptr: *const Complex<T>,
    in_strides: &[isize],
    out_shape: &[usize],
    out_ptr: *mut T,
    out_strides: &[isize],
    axis: usize,
    n: usize,
    norm: Norm,
    conj_in: bool,
) {
    debug_assert!(n >= 1);
    let plan = Plan1d::<T>::new(n, true);
    let scale = norm.scale::<T>(n, true);
    let in_len = in_shape[axis];
    let sa = in_strides[axis];
    let so = out_strides[axis];
    let in_addr = in_ptr as usize;
    let out_addr = out_ptr as usize;

    if out_shape.contains(&0) {
        return;
    }
    let total_elems: usize = out_shape.iter().product();
    let outer_count = total_elems / n;
    let work = n * (n.ilog2() as usize + 1);
    let grain = (GRAIN / work.max(1)).max(1);
    let scratch_len = plan.scratch_len();

    unsafe {
        par::pieces(outer_count, grain, |from, to| {
            let mut buf = vec![Complex::<T>::zero(); n];
            let mut scratch = vec![Complex::<T>::zero(); scratch_len];
            let in_base = in_addr as *const Complex<T>;
            let out_base = out_addr as *mut T;
            for row_idx in from..to {
                let (in_off, out_off) =
                    row_offsets(row_idx, out_shape, axis, in_strides, out_strides);
                let src = in_base.offset(in_off);
                let dst = out_base.offset(out_off);
                fill_hermitian_buf(&mut buf, n, in_len, conj_in, |k| {
                    *src.offset(k as isize * sa)
                });
                plan.execute(&mut buf, &mut scratch, scale);
                for (i, val) in buf.iter().enumerate() {
                    dst.offset(i as isize * so).write(val.re);
                }
            }
        });
    }
}

/// Computes 1-D `irfft` (or `hfft` when `conj_in` is `true`) from real input along `axis`.
///
/// # Safety
/// Same requirements as [`irfft_1d_c2r_raw`].
#[allow(clippy::too_many_arguments)]
pub unsafe fn irfft_1d_r2r_raw<T: ComplexFloat>(
    in_shape: &[usize],
    in_ptr: *const T,
    in_strides: &[isize],
    out_shape: &[usize],
    out_ptr: *mut T,
    out_strides: &[isize],
    axis: usize,
    n: usize,
    norm: Norm,
    conj_in: bool,
) {
    debug_assert!(n >= 1);
    let plan = Plan1d::<T>::new(n, true);
    let scale = norm.scale::<T>(n, true);
    let in_len = in_shape[axis];
    let sa = in_strides[axis];
    let so = out_strides[axis];
    let in_addr = in_ptr as usize;
    let out_addr = out_ptr as usize;

    if out_shape.contains(&0) {
        return;
    }
    let total_elems: usize = out_shape.iter().product();
    let outer_count = total_elems / n;
    let work = n * (n.ilog2() as usize + 1);
    let grain = (GRAIN / work.max(1)).max(1);
    let scratch_len = plan.scratch_len();

    unsafe {
        par::pieces(outer_count, grain, |from, to| {
            let mut buf = vec![Complex::<T>::zero(); n];
            let mut scratch = vec![Complex::<T>::zero(); scratch_len];
            let in_base = in_addr as *const T;
            let out_base = out_addr as *mut T;
            for row_idx in from..to {
                let (in_off, out_off) =
                    row_offsets(row_idx, out_shape, axis, in_strides, out_strides);
                let src = in_base.offset(in_off);
                let dst = out_base.offset(out_off);
                fill_hermitian_buf(&mut buf, n, in_len, conj_in, |k| {
                    Complex::new(*src.offset(k as isize * sa), T::ZERO)
                });
                plan.execute(&mut buf, &mut scratch, scale);
                for (i, val) in buf.iter().enumerate() {
                    dst.offset(i as isize * so).write(val.re);
                }
            }
        });
    }
}

fn c_strides(shape: &[usize]) -> Vec<isize> {
    let mut s = vec![0isize; shape.len()];
    let mut step = 1isize;
    for i in (0..shape.len()).rev() {
        s[i] = step;
        step *= shape[i] as isize;
    }
    s
}

/// Runs intermediate C2C 1-D FFT steps on a contiguous buffer, returning the buffer before the final step.
unsafe fn run_nd_tail<T: ComplexFloat>(
    mut buf: Vec<Complex<T>>,
    mut cur_shape: Vec<usize>,
    axes_rest: &[usize],
    s_rest: &[usize],
    inverse: bool,
    norm: Norm,
) -> (Vec<Complex<T>>, Vec<usize>) {
    for (&ax, &n) in axes_rest.iter().zip(s_rest).rev() {
        let cur_strides = c_strides(&cur_shape);
        if cur_shape[ax] == n {
            unsafe {
                fft_1d_c2c_raw(
                    &cur_shape,
                    buf.as_ptr(),
                    &cur_strides,
                    &cur_shape,
                    buf.as_mut_ptr(),
                    &cur_strides,
                    ax,
                    n,
                    inverse,
                    norm,
                );
            }
        } else {
            let mut next_shape = cur_shape.clone();
            next_shape[ax] = n;
            let next_strides = c_strides(&next_shape);
            let mut next_buf = vec![Complex::zero(); next_shape.iter().product()];
            unsafe {
                fft_1d_c2c_raw(
                    &cur_shape,
                    buf.as_ptr(),
                    &cur_strides,
                    &next_shape,
                    next_buf.as_mut_ptr(),
                    &next_strides,
                    ax,
                    n,
                    inverse,
                    norm,
                );
            }
            buf = next_buf;
            cur_shape = next_shape;
        }
    }
    (buf, cur_shape)
}

/// Computes N-D complex-to-complex FFT or IFFT over `axes` (with `s` lengths, matching NumPy's
/// reverse-axis order).
///
/// # Safety
/// `axes` and `s` must be non-empty of equal length, all `s[i] >= 1`, and `out_shape` must match
/// the transformed shape.
#[allow(clippy::too_many_arguments)]
pub unsafe fn fftn_c2c_raw<T: ComplexFloat>(
    in_shape: &[usize],
    in_ptr: *const Complex<T>,
    in_strides: &[isize],
    out_shape: &[usize],
    out_ptr: *mut Complex<T>,
    out_strides: &[isize],
    axes: &[usize],
    s: &[usize],
    inverse: bool,
    norm: Norm,
) {
    if out_shape.contains(&0) {
        return;
    }
    let k = axes.len();
    if k == 1 {
        unsafe {
            fft_1d_c2c_raw(
                in_shape,
                in_ptr,
                in_strides,
                out_shape,
                out_ptr,
                out_strides,
                axes[0],
                s[0],
                inverse,
                norm,
            );
        }
        return;
    }
    let mut cur_shape = in_shape.to_vec();
    cur_shape[axes[k - 1]] = s[k - 1];
    let cur_strides = c_strides(&cur_shape);
    let mut buf = vec![Complex::zero(); cur_shape.iter().product()];
    unsafe {
        fft_1d_c2c_raw(
            in_shape,
            in_ptr,
            in_strides,
            &cur_shape,
            buf.as_mut_ptr(),
            &cur_strides,
            axes[k - 1],
            s[k - 1],
            inverse,
            norm,
        );
        let (buf, cur_shape) =
            run_nd_tail(buf, cur_shape, &axes[1..k - 1], &s[1..k - 1], inverse, norm);
        let cur_strides = c_strides(&cur_shape);
        fft_1d_c2c_raw(
            &cur_shape,
            buf.as_ptr(),
            &cur_strides,
            out_shape,
            out_ptr,
            out_strides,
            axes[0],
            s[0],
            inverse,
            norm,
        );
    }
}

/// Computes N-D real-to-complex FFT or IFFT over `axes`.
///
/// # Safety
/// Same requirements as [`fftn_c2c_raw`].
#[allow(clippy::too_many_arguments)]
pub unsafe fn fftn_r2c_raw<T: ComplexFloat>(
    in_shape: &[usize],
    in_ptr: *const T,
    in_strides: &[isize],
    out_shape: &[usize],
    out_ptr: *mut Complex<T>,
    out_strides: &[isize],
    axes: &[usize],
    s: &[usize],
    inverse: bool,
    norm: Norm,
) {
    if out_shape.contains(&0) {
        return;
    }
    let k = axes.len();
    if k == 1 {
        unsafe {
            fft_1d_r2c_raw(
                in_shape,
                in_ptr,
                in_strides,
                out_shape,
                out_ptr,
                out_strides,
                axes[0],
                s[0],
                inverse,
                norm,
            );
        }
        return;
    }
    let mut cur_shape = in_shape.to_vec();
    cur_shape[axes[k - 1]] = s[k - 1];
    let cur_strides = c_strides(&cur_shape);
    let mut buf = vec![Complex::zero(); cur_shape.iter().product()];
    unsafe {
        fft_1d_r2c_raw(
            in_shape,
            in_ptr,
            in_strides,
            &cur_shape,
            buf.as_mut_ptr(),
            &cur_strides,
            axes[k - 1],
            s[k - 1],
            inverse,
            norm,
        );
        let (buf, cur_shape) =
            run_nd_tail(buf, cur_shape, &axes[1..k - 1], &s[1..k - 1], inverse, norm);
        let cur_strides = c_strides(&cur_shape);
        fft_1d_c2c_raw(
            &cur_shape,
            buf.as_ptr(),
            &cur_strides,
            out_shape,
            out_ptr,
            out_strides,
            axes[0],
            s[0],
            inverse,
            norm,
        );
    }
}

/// Computes N-D real-input FFT (`rfftn` / `rfft2`).
///
/// # Safety
/// Same requirements as [`fftn_c2c_raw`], with `out_shape[axes[last]] == s[last] / 2 + 1`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn rfftn_raw<T: ComplexFloat>(
    in_shape: &[usize],
    in_ptr: *const T,
    in_strides: &[isize],
    out_shape: &[usize],
    out_ptr: *mut Complex<T>,
    out_strides: &[isize],
    axes: &[usize],
    s: &[usize],
    norm: Norm,
) {
    if out_shape.contains(&0) {
        return;
    }
    let k = axes.len();
    if k == 1 {
        unsafe {
            rfft_1d_raw(
                in_shape,
                in_ptr,
                in_strides,
                out_shape,
                out_ptr,
                out_strides,
                axes[0],
                s[0],
                norm,
                false,
            );
        }
        return;
    }
    let mut cur_shape = in_shape.to_vec();
    cur_shape[axes[k - 1]] = s[k - 1] / 2 + 1;
    let cur_strides = c_strides(&cur_shape);
    let mut buf = vec![Complex::zero(); cur_shape.iter().product()];
    unsafe {
        rfft_1d_raw(
            in_shape,
            in_ptr,
            in_strides,
            &cur_shape,
            buf.as_mut_ptr(),
            &cur_strides,
            axes[k - 1],
            s[k - 1],
            norm,
            false,
        );
        let (buf, cur_shape) =
            run_nd_tail(buf, cur_shape, &axes[1..k - 1], &s[1..k - 1], false, norm);
        let cur_strides = c_strides(&cur_shape);
        fft_1d_c2c_raw(
            &cur_shape,
            buf.as_ptr(),
            &cur_strides,
            out_shape,
            out_ptr,
            out_strides,
            axes[0],
            s[0],
            false,
            norm,
        );
    }
}

/// Computes N-D inverse real FFT (`irfftn` / `irfft2`) from complex input.
///
/// # Safety
/// `axes` and `s` must be non-empty of equal length, with `out_shape[axes[last]] == s[last]`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn irfftn_c2r_raw<T: ComplexFloat>(
    in_shape: &[usize],
    in_ptr: *const Complex<T>,
    in_strides: &[isize],
    out_shape: &[usize],
    out_ptr: *mut T,
    out_strides: &[isize],
    axes: &[usize],
    s: &[usize],
    norm: Norm,
) {
    if out_shape.contains(&0) {
        return;
    }
    let k = axes.len();
    if k == 1 {
        unsafe {
            irfft_1d_c2r_raw(
                in_shape,
                in_ptr,
                in_strides,
                out_shape,
                out_ptr,
                out_strides,
                axes[0],
                s[0],
                norm,
                false,
            );
        }
        return;
    }
    // `irfftn` applies `ifft` to axes[0..k-1] in forward index order, then `irfft` on axes[k-1].
    let mut cur_shape = in_shape.to_vec();
    cur_shape[axes[0]] = s[0];
    let cur_strides = c_strides(&cur_shape);
    let mut buf = vec![Complex::zero(); cur_shape.iter().product()];
    unsafe {
        fft_1d_c2c_raw(
            in_shape,
            in_ptr,
            in_strides,
            &cur_shape,
            buf.as_mut_ptr(),
            &cur_strides,
            axes[0],
            s[0],
            true,
            norm,
        );
        let mut rev_axes: Vec<usize> = axes[1..k - 1].iter().copied().rev().collect();
        let mut rev_s: Vec<usize> = s[1..k - 1].iter().copied().rev().collect();
        let _ = (&mut rev_axes, &mut rev_s);
        let (buf, cur_shape) = run_nd_tail(buf, cur_shape, &rev_axes, &rev_s, true, norm);
        let cur_strides = c_strides(&cur_shape);
        irfft_1d_c2r_raw(
            &cur_shape,
            buf.as_ptr(),
            &cur_strides,
            out_shape,
            out_ptr,
            out_strides,
            axes[k - 1],
            s[k - 1],
            norm,
            false,
        );
    }
}

/// Computes N-D inverse real FFT (`irfftn` / `irfft2`) from real input.
///
/// # Safety
/// Same requirements as [`irfftn_c2r_raw`].
#[allow(clippy::too_many_arguments)]
pub unsafe fn irfftn_r2r_raw<T: ComplexFloat>(
    in_shape: &[usize],
    in_ptr: *const T,
    in_strides: &[isize],
    out_shape: &[usize],
    out_ptr: *mut T,
    out_strides: &[isize],
    axes: &[usize],
    s: &[usize],
    norm: Norm,
) {
    if out_shape.contains(&0) {
        return;
    }
    let k = axes.len();
    if k == 1 {
        unsafe {
            irfft_1d_r2r_raw(
                in_shape,
                in_ptr,
                in_strides,
                out_shape,
                out_ptr,
                out_strides,
                axes[0],
                s[0],
                norm,
                false,
            );
        }
        return;
    }
    let mut cur_shape = in_shape.to_vec();
    cur_shape[axes[0]] = s[0];
    let cur_strides = c_strides(&cur_shape);
    let mut buf = vec![Complex::zero(); cur_shape.iter().product()];
    unsafe {
        fft_1d_r2c_raw(
            in_shape,
            in_ptr,
            in_strides,
            &cur_shape,
            buf.as_mut_ptr(),
            &cur_strides,
            axes[0],
            s[0],
            true,
            norm,
        );
        let rev_axes: Vec<usize> = axes[1..k - 1].iter().copied().rev().collect();
        let rev_s: Vec<usize> = s[1..k - 1].iter().copied().rev().collect();
        let (buf, cur_shape) = run_nd_tail(buf, cur_shape, &rev_axes, &rev_s, true, norm);
        let cur_strides = c_strides(&cur_shape);
        irfft_1d_c2r_raw(
            &cur_shape,
            buf.as_ptr(),
            &cur_strides,
            out_shape,
            out_ptr,
            out_strides,
            axes[k - 1],
            s[k - 1],
            norm,
            false,
        );
    }
}

/// Writes `fftfreq(n, d)` into `out` (`n >= 1`).
///
/// # Safety
/// `out` must be valid for `n` writes spaced by `out_stride`.
pub unsafe fn fftfreq_raw(n: usize, d: f64, out: *mut f64, out_stride: isize) {
    let val = 1.0 / ((n as f64) * d);
    let mid = (n - 1) / 2 + 1;
    unsafe {
        for i in 0..mid {
            out.offset(i as isize * out_stride).write((i as f64) * val);
        }
        let start = -((n / 2) as isize);
        for i in mid..n {
            let k = start + (i - mid) as isize;
            out.offset(i as isize * out_stride).write((k as f64) * val);
        }
    }
}

/// Writes `rfftfreq(n, d)` into `out` (`n >= 1`, length `n / 2 + 1`).
///
/// # Safety
/// `out` must be valid for `n / 2 + 1` writes spaced by `out_stride`.
pub unsafe fn rfftfreq_raw(n: usize, d: f64, out: *mut f64, out_stride: isize) {
    let val = 1.0 / ((n as f64) * d);
    let len = n / 2 + 1;
    unsafe {
        for i in 0..len {
            out.offset(i as isize * out_stride).write((i as f64) * val);
        }
    }
}

/// Shifts zero-frequency components to the center (`fftshift`) or back (`ifftshift`) across `axes`.
///
/// # Safety
/// `src` and `dst` must not overlap and must be valid for `shape` with byte strides `src_strides`
/// and `dst_strides`, where each element has size `elem_size`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn fftshift_raw(
    shape: &[usize],
    axes: &[usize],
    inverse: bool,
    src: *const u8,
    src_strides: &[isize],
    dst: *mut u8,
    dst_strides: &[isize],
    elem_size: usize,
) {
    if shape.is_empty() || shape.contains(&0) {
        return;
    }
    let ndim = shape.len();
    let mut shifts = [0isize; MAX_NDIM];
    for &ax in axes {
        let s = (shape[ax] / 2) as isize;
        shifts[ax] += if inverse { -s } else { s };
    }
    let mut norm_shifts = [0usize; MAX_NDIM];
    for i in 0..ndim {
        norm_shifts[i] = shifts[i].rem_euclid(shape[i] as isize) as usize;
    }

    let last = ndim - 1;
    let last_len = shape[last];
    let last_shift = norm_shifts[last];
    let outer_count: usize = shape[..last].iter().product::<usize>();
    let sa_last = src_strides[last];
    let sd_last = dst_strides[last];
    let contiguous_last = sa_last == elem_size as isize && sd_last == elem_size as isize;

    for outer_idx in 0..outer_count {
        let mut rem = outer_idx;
        let mut src_off = 0isize;
        let mut dst_off = 0isize;
        for d in (0..last).rev() {
            let dim = shape[d];
            let dst_i = rem % dim;
            rem /= dim;
            let src_i = (dst_i + dim - norm_shifts[d]) % dim;
            dst_off += (dst_i as isize) * dst_strides[d];
            src_off += (src_i as isize) * src_strides[d];
        }
        unsafe {
            let s_row = src.offset(src_off);
            let d_row = dst.offset(dst_off);
            if contiguous_last {
                if last_shift > 0 {
                    std::ptr::copy_nonoverlapping(
                        s_row.add((last_len - last_shift) * elem_size),
                        d_row,
                        last_shift * elem_size,
                    );
                }
                if last_len > last_shift {
                    std::ptr::copy_nonoverlapping(
                        s_row,
                        d_row.add(last_shift * elem_size),
                        (last_len - last_shift) * elem_size,
                    );
                }
            } else {
                for i in 0..last_len {
                    let src_i = (i + last_len - last_shift) % last_len;
                    std::ptr::copy_nonoverlapping(
                        s_row.offset(src_i as isize * sa_last),
                        d_row.offset(i as isize * sd_last),
                        elem_size,
                    );
                }
            }
        }
    }
}

// ============================================================================
// High-level pure Rust `Array` API
// ============================================================================

fn resolve_axis(axis: isize, ndim: usize) -> Result<usize> {
    let resolved = if axis < 0 { axis + ndim as isize } else { axis };
    usize::try_from(resolved)
        .ok()
        .filter(|&a| a < ndim)
        .ok_or(Error::AxisOutOfRange {
            axis: axis.unsigned_abs(),
            ndim,
        })
}

fn c_element_strides(shape: &[usize]) -> Vec<isize> {
    c_strides(shape)
}

/// 1-D discrete Fourier transform of a complex array.
pub fn fft<T: ComplexFloat>(
    a: impl AsView<Complex<T>>,
    n: Option<usize>,
    axis: isize,
    norm: Norm,
) -> Result<Array<Complex<T>>> {
    fft_or_ifft(a, n, axis, false, norm)
}

/// 1-D inverse discrete Fourier transform of a complex array.
pub fn ifft<T: ComplexFloat>(
    a: impl AsView<Complex<T>>,
    n: Option<usize>,
    axis: isize,
    norm: Norm,
) -> Result<Array<Complex<T>>> {
    fft_or_ifft(a, n, axis, true, norm)
}

fn fft_or_ifft<T: ComplexFloat>(
    a: impl AsView<Complex<T>>,
    n: Option<usize>,
    axis: isize,
    inverse: bool,
    norm: Norm,
) -> Result<Array<Complex<T>>> {
    let v = a.as_view();
    let in_shape = v.shape();
    let ax = resolve_axis(axis, in_shape.len())?;
    let n = n.unwrap_or(in_shape[ax]);
    if n == 0 {
        return Err(Error::InvalidValue);
    }
    let mut out_shape = in_shape.to_vec();
    out_shape[ax] = n;
    let mut out = Array::zeros(&out_shape)?;
    let out_strides = c_element_strides(&out_shape);
    unsafe {
        fft_1d_c2c_raw(
            in_shape,
            v.ptr,
            v.layout.strides(),
            &out_shape,
            out.as_mut_slice().as_mut_ptr(),
            &out_strides,
            ax,
            n,
            inverse,
            norm,
        );
    }
    Ok(out)
}

/// 2-D discrete Fourier transform of a complex array.
pub fn fft2<T: ComplexFloat>(
    a: impl AsView<Complex<T>>,
    s: Option<&[usize]>,
    axes: Option<&[isize]>,
    norm: Norm,
) -> Result<Array<Complex<T>>> {
    fftn(a, s, Some(axes.unwrap_or(&[-2, -1])), norm)
}

/// 2-D inverse discrete Fourier transform of a complex array.
pub fn ifft2<T: ComplexFloat>(
    a: impl AsView<Complex<T>>,
    s: Option<&[usize]>,
    axes: Option<&[isize]>,
    norm: Norm,
) -> Result<Array<Complex<T>>> {
    ifftn(a, s, Some(axes.unwrap_or(&[-2, -1])), norm)
}

fn prepare_nd_args(
    in_shape: &[usize],
    s: Option<&[usize]>,
    axes: Option<&[isize]>,
    invreal: bool,
) -> Result<(Vec<usize>, Vec<usize>)> {
    let ndim = in_shape.len();
    let axes_resolved: Vec<usize> = match axes {
        Some(ax_list) => ax_list
            .iter()
            .map(|&ax| resolve_axis(ax, ndim))
            .collect::<Result<Vec<_>>>()?,
        None => (0..ndim).collect(),
    };
    let mut s_resolved: Vec<usize> = match s {
        Some(s_list) => {
            if s_list.len() != axes_resolved.len() {
                return Err(Error::ShapeMismatch);
            }
            s_list.to_vec()
        }
        None => axes_resolved.iter().map(|&ax| in_shape[ax]).collect(),
    };
    if invreal
        && s.is_none()
        && let Some(last) = s_resolved.last_mut()
    {
        *last = last.saturating_sub(1) * 2;
    }
    if s_resolved.contains(&0) {
        return Err(Error::InvalidValue);
    }
    Ok((s_resolved, axes_resolved))
}

/// N-D discrete Fourier transform of a complex array.
pub fn fftn<T: ComplexFloat>(
    a: impl AsView<Complex<T>>,
    s: Option<&[usize]>,
    axes: Option<&[isize]>,
    norm: Norm,
) -> Result<Array<Complex<T>>> {
    fftn_or_ifftn(a, s, axes, false, norm)
}

/// N-D inverse discrete Fourier transform of a complex array.
pub fn ifftn<T: ComplexFloat>(
    a: impl AsView<Complex<T>>,
    s: Option<&[usize]>,
    axes: Option<&[isize]>,
    norm: Norm,
) -> Result<Array<Complex<T>>> {
    fftn_or_ifftn(a, s, axes, true, norm)
}

fn fftn_or_ifftn<T: ComplexFloat>(
    a: impl AsView<Complex<T>>,
    s: Option<&[usize]>,
    axes: Option<&[isize]>,
    inverse: bool,
    norm: Norm,
) -> Result<Array<Complex<T>>> {
    let v = a.as_view();
    let in_shape = v.shape();
    let (s_res, axes_res) = prepare_nd_args(in_shape, s, axes, false)?;
    if axes_res.is_empty() {
        let mut out = Array::zeros(in_shape)?;
        let out_strides = c_element_strides(in_shape);
        unsafe {
            crate::kernels::walk::unary(
                in_shape,
                (v.ptr, v.layout.strides()),
                (out.as_mut_slice().as_mut_ptr(), &out_strides),
                |z| z,
            );
        }
        return Ok(out);
    }
    let mut out_shape = in_shape.to_vec();
    for (&ax, &n) in axes_res.iter().zip(&s_res).rev() {
        out_shape[ax] = n;
    }
    let mut out = Array::zeros(&out_shape)?;
    let out_strides = c_element_strides(&out_shape);
    unsafe {
        fftn_c2c_raw(
            in_shape,
            v.ptr,
            v.layout.strides(),
            &out_shape,
            out.as_mut_slice().as_mut_ptr(),
            &out_strides,
            &axes_res,
            &s_res,
            inverse,
            norm,
        );
    }
    Ok(out)
}

/// 1-D discrete Fourier transform for real input.
pub fn rfft<T: ComplexFloat>(
    a: impl AsView<T>,
    n: Option<usize>,
    axis: isize,
    norm: Norm,
) -> Result<Array<Complex<T>>> {
    let v = a.as_view();
    let in_shape = v.shape();
    let ax = resolve_axis(axis, in_shape.len())?;
    let n = n.unwrap_or(in_shape[ax]);
    if n == 0 {
        return Err(Error::InvalidValue);
    }
    let mut out_shape = in_shape.to_vec();
    out_shape[ax] = n / 2 + 1;
    let mut out = Array::zeros(&out_shape)?;
    let out_strides = c_element_strides(&out_shape);
    unsafe {
        rfft_1d_raw(
            in_shape,
            v.ptr,
            v.layout.strides(),
            &out_shape,
            out.as_mut_slice().as_mut_ptr(),
            &out_strides,
            ax,
            n,
            norm,
            false,
        );
    }
    Ok(out)
}

/// Inverse of [`rfft`].
pub fn irfft<T: ComplexFloat>(
    a: impl AsView<Complex<T>>,
    n: Option<usize>,
    axis: isize,
    norm: Norm,
) -> Result<Array<T>> {
    let v = a.as_view();
    let in_shape = v.shape();
    let ax = resolve_axis(axis, in_shape.len())?;
    let n = n.unwrap_or_else(|| in_shape[ax].saturating_sub(1) * 2);
    if n == 0 {
        return Err(Error::InvalidValue);
    }
    let mut out_shape = in_shape.to_vec();
    out_shape[ax] = n;
    let mut out = Array::zeros(&out_shape)?;
    let out_strides = c_element_strides(&out_shape);
    unsafe {
        irfft_1d_c2r_raw(
            in_shape,
            v.ptr,
            v.layout.strides(),
            &out_shape,
            out.as_mut_slice().as_mut_ptr(),
            &out_strides,
            ax,
            n,
            norm,
            false,
        );
    }
    Ok(out)
}

/// 2-D discrete Fourier transform for real input.
pub fn rfft2<T: ComplexFloat>(
    a: impl AsView<T>,
    s: Option<&[usize]>,
    axes: Option<&[isize]>,
    norm: Norm,
) -> Result<Array<Complex<T>>> {
    rfftn(a, s, Some(axes.unwrap_or(&[-2, -1])), norm)
}

/// Inverse of [`rfft2`].
pub fn irfft2<T: ComplexFloat>(
    a: impl AsView<Complex<T>>,
    s: Option<&[usize]>,
    axes: Option<&[isize]>,
    norm: Norm,
) -> Result<Array<T>> {
    irfftn(a, s, Some(axes.unwrap_or(&[-2, -1])), norm)
}

/// N-D discrete Fourier transform for real input.
pub fn rfftn<T: ComplexFloat>(
    a: impl AsView<T>,
    s: Option<&[usize]>,
    axes: Option<&[isize]>,
    norm: Norm,
) -> Result<Array<Complex<T>>> {
    let v = a.as_view();
    let in_shape = v.shape();
    let (s_res, axes_res) = prepare_nd_args(in_shape, s, axes, false)?;
    if axes_res.is_empty() {
        return Err(Error::InvalidValue);
    }
    let k = axes_res.len();
    let mut out_shape = in_shape.to_vec();
    out_shape[axes_res[k - 1]] = s_res[k - 1] / 2 + 1;
    for i in (0..k - 1).rev() {
        out_shape[axes_res[i]] = s_res[i];
    }
    let mut out = Array::zeros(&out_shape)?;
    let out_strides = c_element_strides(&out_shape);
    unsafe {
        rfftn_raw(
            in_shape,
            v.ptr,
            v.layout.strides(),
            &out_shape,
            out.as_mut_slice().as_mut_ptr(),
            &out_strides,
            &axes_res,
            &s_res,
            norm,
        );
    }
    Ok(out)
}

/// Inverse of [`rfftn`].
pub fn irfftn<T: ComplexFloat>(
    a: impl AsView<Complex<T>>,
    s: Option<&[usize]>,
    axes: Option<&[isize]>,
    norm: Norm,
) -> Result<Array<T>> {
    let v = a.as_view();
    let in_shape = v.shape();
    let (s_res, axes_res) = prepare_nd_args(in_shape, s, axes, true)?;
    if axes_res.is_empty() {
        return Err(Error::InvalidValue);
    }
    let k = axes_res.len();
    let mut out_shape = in_shape.to_vec();
    for i in 0..k {
        out_shape[axes_res[i]] = s_res[i];
    }
    let mut out = Array::zeros(&out_shape)?;
    let out_strides = c_element_strides(&out_shape);
    unsafe {
        irfftn_c2r_raw(
            in_shape,
            v.ptr,
            v.layout.strides(),
            &out_shape,
            out.as_mut_slice().as_mut_ptr(),
            &out_strides,
            &axes_res,
            &s_res,
            norm,
        );
    }
    Ok(out)
}

/// 1-D FFT of a Hermitian-symmetric complex signal, returning real output.
pub fn hfft<T: ComplexFloat>(
    a: impl AsView<Complex<T>>,
    n: Option<usize>,
    axis: isize,
    norm: Norm,
) -> Result<Array<T>> {
    let v = a.as_view();
    let in_shape = v.shape();
    let ax = resolve_axis(axis, in_shape.len())?;
    let n = n.unwrap_or_else(|| in_shape[ax].saturating_sub(1) * 2);
    if n == 0 {
        return Err(Error::InvalidValue);
    }
    let mut out_shape = in_shape.to_vec();
    out_shape[ax] = n;
    let mut out = Array::zeros(&out_shape)?;
    let out_strides = c_element_strides(&out_shape);
    unsafe {
        irfft_1d_c2r_raw(
            in_shape,
            v.ptr,
            v.layout.strides(),
            &out_shape,
            out.as_mut_slice().as_mut_ptr(),
            &out_strides,
            ax,
            n,
            norm.swap(),
            true,
        );
    }
    Ok(out)
}

/// Inverse of [`hfft`]: 1-D transform of a real signal into its Hermitian-symmetric spectrum.
pub fn ihfft<T: ComplexFloat>(
    a: impl AsView<T>,
    n: Option<usize>,
    axis: isize,
    norm: Norm,
) -> Result<Array<Complex<T>>> {
    let v = a.as_view();
    let in_shape = v.shape();
    let ax = resolve_axis(axis, in_shape.len())?;
    let n = n.unwrap_or(in_shape[ax]);
    if n == 0 {
        return Err(Error::InvalidValue);
    }
    let mut out_shape = in_shape.to_vec();
    out_shape[ax] = n / 2 + 1;
    let mut out = Array::zeros(&out_shape)?;
    let out_strides = c_element_strides(&out_shape);
    unsafe {
        rfft_1d_raw(
            in_shape,
            v.ptr,
            v.layout.strides(),
            &out_shape,
            out.as_mut_slice().as_mut_ptr(),
            &out_strides,
            ax,
            n,
            norm.swap(),
            true,
        );
    }
    Ok(out)
}

/// Returns the discrete Fourier transform sample frequencies for window length `n` and spacing `d`.
pub fn fftfreq(n: usize, d: f64) -> Result<Array<f64>> {
    if n == 0 || d == 0.0 {
        return Err(Error::InvalidValue);
    }
    let mut out = Array::zeros(&[n])?;
    unsafe {
        fftfreq_raw(n, d, out.as_mut_slice().as_mut_ptr(), 1);
    }
    Ok(out)
}

/// Returns the discrete Fourier transform sample frequencies for `rfft` (`n / 2 + 1` elements).
pub fn rfftfreq(n: usize, d: f64) -> Result<Array<f64>> {
    if n == 0 || d == 0.0 {
        return Err(Error::InvalidValue);
    }
    let len = n / 2 + 1;
    let mut out = Array::zeros(&[len])?;
    unsafe {
        rfftfreq_raw(n, d, out.as_mut_slice().as_mut_ptr(), 1);
    }
    Ok(out)
}

/// Shifts the zero-frequency component to the center of the spectrum.
pub fn fftshift<T: Copy + Default>(x: impl AsView<T>, axes: Option<&[isize]>) -> Result<Array<T>> {
    shift_impl(x, axes, false)
}

/// Inverse of [`fftshift`].
pub fn ifftshift<T: Copy + Default>(x: impl AsView<T>, axes: Option<&[isize]>) -> Result<Array<T>> {
    shift_impl(x, axes, true)
}

fn shift_impl<T: Copy + Default>(
    x: impl AsView<T>,
    axes: Option<&[isize]>,
    inverse: bool,
) -> Result<Array<T>> {
    let v = x.as_view();
    let shape = v.shape();
    if shape.is_empty() {
        return Err(Error::InvalidValue);
    }
    let ndim = shape.len();
    let axes_resolved: Vec<usize> = match axes {
        Some(ax_list) => ax_list
            .iter()
            .map(|&ax| resolve_axis(ax, ndim))
            .collect::<Result<Vec<_>>>()?,
        None => (0..ndim).collect(),
    };
    let mut out = Array::<T>::zeros(shape)?;
    let elem_size = size_of::<T>();
    let src_bytes: Vec<isize> = v
        .layout
        .strides()
        .iter()
        .map(|&s| s * elem_size as isize)
        .collect();
    let dst_bytes: Vec<isize> = c_strides(shape)
        .into_iter()
        .map(|s| s * elem_size as isize)
        .collect();
    unsafe {
        fftshift_raw(
            shape,
            &axes_resolved,
            inverse,
            v.ptr.cast(),
            &src_bytes,
            out.as_mut_slice().as_mut_ptr().cast(),
            &dst_bytes,
            elem_size,
        );
    }
    Ok(out)
}
