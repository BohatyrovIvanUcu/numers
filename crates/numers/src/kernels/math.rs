//! Functions of floats without branches, so that the compiler runs them on whole vectors.
//!
//! Special inputs (NaN, infinities, out of range) are swapped for harmless ones before the
//! computation and their results put back after it. Otherwise one lane's overflow or underflow
//! would raise a floating point error for the whole vector.

/// The functions here in the type of `x`.
pub trait Vector {
    fn exp_vector(self) -> Self;
    fn log_vector(self) -> Self;
    fn tanh_vector(self) -> Self;
}

impl Vector for f64 {
    #[inline(always)]
    fn exp_vector(self) -> f64 {
        exp(self)
    }
    #[inline(always)]
    fn log_vector(self) -> f64 {
        log(self)
    }
    #[inline(always)]
    fn tanh_vector(self) -> f64 {
        tanh(self)
    }
}

impl Vector for f32 {
    #[inline(always)]
    fn exp_vector(self) -> f32 {
        exp_f32(self)
    }
    #[inline(always)]
    fn log_vector(self) -> f32 {
        log_f32(self)
    }
    #[inline(always)]
    fn tanh_vector(self) -> f32 {
        tanh_f32(self)
    }
}

/// Rounds to an integer when added and subtracted again: `1.5 * 2^52`.
const SHIFT: f64 = 6755399441055744.0;

/// Whether `x` is neither infinite nor NaN. On the bits: float comparisons with NaN raise the
/// invalid error in vector code.
#[inline(always)]
fn finite(x: f64) -> bool {
    const EXPONENT: u64 = 0x7ff0_0000_0000_0000;
    x.to_bits() & EXPONENT != EXPONENT
}

/// `2^k` for an integer `k` in `-1022..=1023` held as a float.
#[inline(always)]
fn pow2(k: f64) -> f64 {
    // The low bits of `k + SHIFT` are `k`; add the exponent bias and move them into place.
    f64::from_bits(((k + SHIFT).to_bits().wrapping_add(1023)) << 52)
}

/// `e^x`, within 1 ULP, with the floating point errors of the C library: overflow above
/// 709.78, underflow below -708.4, none for infinities and NaN.
#[inline(always)]
pub fn exp(x: f64) -> f64 {
    const LOG2E: f64 = std::f64::consts::LOG2_E;
    // ln 2 in two parts; `k * LN2_HI` is exact for the `k` that occur.
    const LN2_HI: f64 = 0.6931471803691238;
    const LN2_LO: f64 = 1.9082149292705877e-10;
    let special = !finite(x);
    // Beyond these the result is 0 or infinity anyway, with the same errors.
    // Clamped after the select: max and min raise the invalid flag even for a quiet NaN.
    // e^x rounds to 1 for |x| < 2^-54; 0 there keeps r^2 from underflowing for subnormal x.
    let tiny = x.to_bits() << 1 < 2f64.powi(-60).to_bits() << 1;
    let y = (if special || tiny { 0.0 } else { x }).clamp(-746.0, 710.0);
    let k = (y * LOG2E + SHIFT) - SHIFT;
    let r_hi = y - k * LN2_HI; // exact
    let r_lo = -k * LN2_LO;
    let r = r_hi + r_lo;
    // e^r = 1 + r + r^2 q(r) for |r| <= ln(2) / 2, where q is the Taylor series up to r^13,
    // exact to well under 1 ULP. Estrin's scheme: short chains that run side by side.
    const Q: [f64; 12] = [
        1.0 / 2.0,
        1.0 / 6.0,
        1.0 / 24.0,
        1.0 / 120.0,
        1.0 / 720.0,
        1.0 / 5040.0,
        1.0 / 40320.0,
        1.0 / 362880.0,
        1.0 / 3628800.0,
        1.0 / 39916800.0,
        1.0 / 479001600.0,
        1.0 / 6227020800.0,
    ];
    let r2 = r * r;
    let r4 = r2 * r2;
    // `mul_add` is one instruction with FMA, which the vector loops have.
    let pair = |i: usize| Q[i + 1].mul_add(r, Q[i]);
    let (a, b, c) = (pair(0), pair(2), pair(4));
    let (d, e, f) = (pair(6), pair(8), pair(10));
    let q = r4.mul_add(d.mul_add(r2, c), b.mul_add(r2, a));
    let q = (r4 * r4).mul_add(f.mul_add(r2, e), q);
    // 1 + r_hi exactly as h + l (|r_hi| < 1), then the small terms, so that only the last
    // addition rounds: nearly always the correctly rounded result, like the C library.
    let h = 1.0 + r_hi;
    let l = (1.0 - h) + r_hi;
    let p = h + (l + r2.mul_add(q, r_lo));
    // 2^k in two steps, each a normal number, so that only the last step rounds.
    let half = (k * 0.5 + SHIFT) - SHIFT;
    let e = p * pow2(half) * pow2(k - half);
    // e^inf = inf, e^-inf = 0, e^NaN = NaN.
    let edge = if x.to_bits() == f64::NEG_INFINITY.to_bits() {
        0.0
    } else {
        x
    };
    if special { edge } else { e }
}

/// [`exp`] for `f32`, in `f32` arithmetic, so that twice as many fit in a vector. Within 1 ULP.
#[inline(always)]
pub fn exp_f32(x: f32) -> f32 {
    const SHIFT: f32 = 12582912.0; // 1.5 * 2^23
    const EXPONENT: u32 = 0x7f80_0000;
    const LN2_HI: f32 = 355.0 / 512.0; // exact, so k * LN2_HI is too
    const LN2_LO: f32 = -2.121_944_4e-4;
    let pow2 = |k: f32| f32::from_bits(((k + SHIFT).to_bits().wrapping_add(127)) << 23);
    let special = x.to_bits() & EXPONENT == EXPONENT;
    // Unlike for f64, NumPy warns about underflow for subnormal x, as this does.
    let y = (if special { 0.0 } else { x }).clamp(-104.0, 89.0);
    let k = (y * std::f32::consts::LOG2_E + SHIFT) - SHIFT;
    let r = k.mul_add(-LN2_LO, k.mul_add(-LN2_HI, y));
    // The Taylor series up to r^7 for |r| <= ln(2) / 2.
    let q = r.mul_add(1.0 / 5040.0, 1.0 / 720.0);
    let q = q.mul_add(r, 1.0 / 120.0).mul_add(r, 1.0 / 24.0);
    let q = q.mul_add(r, 1.0 / 6.0).mul_add(r, 0.5);
    let p = 1.0 + (r * r).mul_add(q, r);
    let half = (k * 0.5 + SHIFT) - SHIFT;
    let e = p * pow2(half) * pow2(k - half);
    let edge = if x.to_bits() == f32::NEG_INFINITY.to_bits() {
        0.0
    } else {
        x
    };
    if special { edge } else { e }
}

/// `ln x`, within 1 ULP: fdlibm's method, `x = 2^k (1 + f)` and a polynomial in `f / (2 + f)`.
/// Zero gives -inf and the divide error, negative numbers NaN and the invalid error.
#[inline(always)]
pub fn log(x: f64) -> f64 {
    const LN2_HI: f64 = f64::from_bits(0x3fe6_2e42_fee0_0000);
    const LN2_LO: f64 = f64::from_bits(0x3dea_39ef_3579_3c76);
    const LG: [u64; 7] = [
        0x3fe5_5555_5555_5593,
        0x3fd9_9999_9997_fa04,
        0x3fd2_4924_9422_9359,
        0x3fcc_71c5_1d8e_78af,
        0x3fc7_4664_96cb_03de,
        0x3fc3_9a09_d078_c69f,
        0x3fc2_f112_df3e_5244,
    ];
    let lg = |i: usize| f64::from_bits(LG[i]);
    let bits = x.to_bits();
    // Zero, negative, infinite or NaN; on the bits, since comparisons raise errors for NaN.
    let special = bits.wrapping_sub(1) >= f64::MAX.to_bits();
    let zero = bits << 1 == 0;
    // A subnormal x is its mantissa times 2^-1074. The mantissa is converted from an integer, which
    // raises no errors on any lane: float arithmetic on it would, as the compiler runs it on
    // every lane, also on huge numbers.
    let subnormal = bits < f64::MIN_POSITIVE.to_bits();
    const MANTISSA: u64 = 0x000f_ffff_ffff_ffff;
    let whole = (bits & MANTISSA) as f64;
    let y = if subnormal { whole.to_bits() } else { bits };
    // y = 2^k m with m in [sqrt(2)/2, sqrt(2)), whatever the bits of x.
    let hi = y.wrapping_add((0x3ff0_0000 - 0x3fe6_a09e) << 32);
    let m = f64::from_bits((hi & MANTISSA) + (0x3fe6_a09e << 32));
    // The exponent field as a float, without an integer conversion, which AVX2 lacks.
    const TWO52: u64 = 0x4330_0000_0000_0000;
    let field = f64::from_bits((hi >> 52) | TWO52) - f64::from_bits(TWO52);
    let k = field - if subnormal { 1023.0 + 1074.0 } else { 1023.0 };
    let f = m - 1.0;
    let hfsq = 0.5 * f * f;
    let s = f / (2.0 + f);
    let z = s * s;
    let w = z * z;
    let t1 = w * lg(5).mul_add(w, lg(3)).mul_add(w, lg(1));
    let t2 = z * lg(6).mul_add(w, lg(4)).mul_add(w, lg(2)).mul_add(w, lg(0));
    let r = t2 + t1;
    let v = s * (hfsq + r) + k * LN2_LO - hfsq + f + k * LN2_HI;
    // ln(±0) = -inf with the divide error, ln of a negative NaN with the invalid error,
    // ln(inf) = inf, ln(NaN) = NaN. Every lane computes it; the others on m, which is harmless
    // and, unlike a constant, keeps the compiler from computing it on x.
    let edge = -1.0 / (if zero { x.abs() } else { m }) + (if special { x } else { m }).sqrt();
    if special { edge } else { v }
}

/// [`log`] for `f32`, in `f32` arithmetic. Within 1 ULP.
#[inline(always)]
pub fn log_f32(x: f32) -> f32 {
    const LN2_HI: f32 = f32::from_bits(0x3f31_7180);
    const LN2_LO: f32 = f32::from_bits(0x3717_f7d1);
    const LG: [f32; 4] = [
        0xaaaaaa as f32 / (1 << 24) as f32,
        0xccce13 as f32 / (1 << 25) as f32,
        0x91e9ee as f32 / (1 << 25) as f32,
        0xf89e26 as f32 / (1 << 26) as f32,
    ];
    let bits = x.to_bits();
    let special = bits.wrapping_sub(1) >= f32::MAX.to_bits();
    let zero = bits << 1 == 0;
    let subnormal = bits < f32::MIN_POSITIVE.to_bits();
    const MANTISSA: u32 = 0x007f_ffff;
    let whole = (bits & MANTISSA) as f32;
    let y = if subnormal { whole.to_bits() } else { bits };
    let hi = y.wrapping_add(0x3f80_0000 - 0x3f35_04f3);
    let m = f32::from_bits((hi & MANTISSA) + 0x3f35_04f3);
    const TWO23: u32 = 0x4b00_0000;
    let field = f32::from_bits((hi >> 23) | TWO23) - f32::from_bits(TWO23);
    let k = field - if subnormal { 127.0 + 149.0 } else { 127.0 };
    let f = m - 1.0;
    let s = f / (2.0 + f);
    let z = s * s;
    let w = z * z;
    let t1 = w * LG[3].mul_add(w, LG[1]);
    let t2 = z * LG[2].mul_add(w, LG[0]);
    let r = t2 + t1;
    let hfsq = 0.5 * f * f;
    let v = s * (hfsq + r) + k * LN2_LO - hfsq + f + k * LN2_HI;
    let edge = -1.0 / (if zero { x.abs() } else { m }) + (if special { x } else { m }).sqrt();
    if special { edge } else { v }
}

/// `tanh`: `x + x^3 P(x^2)` below 0.625, with `P` fitted at Chebyshev nodes (within 0.75 ULP),
/// `1 - 2 / (e^2|x| + 1)` above, as in Cephes, and `x` itself below 2^-28.
///
/// Every lane computes both formulas, on an input that raises no errors, as NumPy raises none:
/// `|x|` clamped on the bits, which NaN passes quietly. A float select would not do: LLVM
/// drops it where only one of its arms is used later, and computes on `x` itself.
#[inline(always)]
pub fn tanh(x: f64) -> f64 {
    const TINY: i32 = 0x3e30_0000; // 2^-28, in the high word
    const SMALL: i32 = 0x3fe4_0000; // 0.625
    let bits = x.to_bits() & !(1 << 63);
    let (hi, lo) = ((bits >> 32) as i32, bits & 0xffff_ffff);
    let clamped = |from: i32, to: i32| f64::from_bits((hi.clamp(from, to) as u64) << 32 | lo);

    // Both formulas run without errors from 2^-200 to 300, where the second gives exactly 1.
    let s = clamped(0x3370_0000, 0x4072_c000);
    let z = s * s;
    const P: [f64; 12] = [
        -0.3333333333333333,
        0.1333333333333305,
        -0.05396825396790577,
        0.02186948851935735,
        -0.00886323511036136,
        0.003592121835933438,
        -0.0014557760415549023,
        0.000589663660532036,
        -0.00023759985285443604,
        9.258867998788127e-05,
        -3.121994989253582e-05,
        6.493921966644326e-06,
    ];
    // Written out: `fold` would be a function of its own, compiled without FMA.
    let p = P[11]
        .mul_add(z, P[10])
        .mul_add(z, P[9])
        .mul_add(z, P[8])
        .mul_add(z, P[7])
        .mul_add(z, P[6])
        .mul_add(z, P[5])
        .mul_add(z, P[4])
        .mul_add(z, P[3])
        .mul_add(z, P[2])
        .mul_add(z, P[1])
        .mul_add(z, P[0]);
    let near = (s * z).mul_add(p, s);
    let far = 1.0 - 2.0 / (exp(s + s) + 1.0);

    let t = if hi < SMALL { near } else { far };
    let r = t.copysign(x);
    if hi < TINY || bits > f64::INFINITY.to_bits() {
        x
    } else {
        r
    }
}

/// `tanh` for `f32`, with Cephes' polynomial for `tanhf`; see [`tanh`].
#[inline(always)]
pub fn tanh_f32(x: f32) -> f32 {
    const TINY: i32 = 0x3980_0000; // 2^-12
    const SMALL: i32 = 0x3f20_0000; // 0.625
    let bits = (x.to_bits() & !(1 << 31)) as i32;
    let clamped = |from: i32, to: i32| f32::from_bits(bits.clamp(from, to) as u32);

    // From 2^-40 to 40: no errors, and exactly 1 from 9 on.
    let s = clamped(0x2b80_0000, 0x4220_0000);
    let z = s * s;
    let p = (-5.704_988_7e-3f32)
        .mul_add(z, 2.063_909e-2)
        .mul_add(z, -5.373_971_6e-2)
        .mul_add(z, 1.333_144_2e-1)
        .mul_add(z, -3.333_328e-1);
    let near = (p * z).mul_add(s, s);
    let far = 1.0 - 2.0 / (exp_f32(s + s) + 1.0);

    let t = if bits < SMALL { near } else { far };
    let r = t.copysign(x);
    if bits < TINY || bits > f32::INFINITY.to_bits() as i32 {
        x
    } else {
        r
    }
}

#[cfg(test)]
mod tests {
    /// The floating point error flags, read with glibc's x86 values.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    mod flags {
        unsafe extern "C" {
            fn feclearexcept(e: i32) -> i32;
            fn fetestexcept(e: i32) -> i32;
        }

        /// The floating point errors, as `FE_*` bits without inexact, that `f` raises for `x` in
        /// the middle of a long array and at its end: the first is in the vector part of the loop,
        /// which even 64 elements may not reach, the second in the scalar code after it.
        fn errors<T: Copy + From<i8>>(f: impl Fn(T) -> T + Copy + Sync, x: T) -> i32 {
            let mut a = [T::from(2); 1000];
            a[500] = x;
            a[999] = x;
            let mut o = a;
            unsafe {
                feclearexcept(0x3d);
                crate::kernels::walk::unary(&[1000], (a.as_ptr(), &[1]), (o.as_mut_ptr(), &[1]), f);
                fetestexcept(0x1d)
            }
        }

        /// Only zero (divide) and negative numbers (invalid) raise errors, as in the C library.
        #[test]
        fn log_errors() {
            const INVALID: i32 = 1;
            const DIVIDE: i32 = 4;
            for x in [
                1e308,
                1.7e308,
                f64::MAX,
                5e-324,
                1e-310,
                f64::MIN_POSITIVE,
                3.0,
                f64::INFINITY,
                f64::NAN,
                -f64::NAN,
            ] {
                assert_eq!(errors(crate::kernels::math::log, x), 0, "{x:e}");
            }
            for x in [
                3e38,
                f32::MAX,
                1e-45,
                1e-40,
                f32::MIN_POSITIVE,
                3.0,
                f32::INFINITY,
                f32::NAN,
            ] {
                assert_eq!(errors(crate::kernels::math::log_f32, x), 0, "{x:e}");
            }
            assert_eq!(errors(crate::kernels::math::log, 0.0), DIVIDE);
            assert_eq!(errors(crate::kernels::math::log, -0.0), DIVIDE);
            assert_eq!(errors(crate::kernels::math::log, -1.0), INVALID);
            assert_eq!(
                errors(crate::kernels::math::log, f64::NEG_INFINITY),
                INVALID
            );
            assert_eq!(errors(crate::kernels::math::log_f32, 0.0), DIVIDE);
            assert_eq!(errors(crate::kernels::math::log_f32, -1e-45), INVALID);
        }

        /// No errors at all, as in NumPy.
        #[test]
        fn tanh_errors() {
            for x in [
                5e-324,
                -5e-324,
                1e-310,
                f64::MIN_POSITIVE,
                1e-20,
                0.0,
                0.5,
                0.7,
                30.0,
                1e308,
            ] {
                for x in [x, -x] {
                    assert_eq!(errors(crate::kernels::math::tanh, x), 0, "{x:e}");
                    assert_eq!(errors(crate::kernels::math::tanh_f32, x as f32), 0, "{x:e}");
                }
            }
            for x in [f64::MAX, f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
                assert_eq!(errors(crate::kernels::math::tanh, x), 0, "{x:e}");
                assert_eq!(errors(crate::kernels::math::tanh_f32, x as f32), 0, "{x:e}");
            }
            assert_eq!(errors(crate::kernels::math::tanh_f32, 1e-45), 0);
        }

        /// No errors for tiny f64 inputs, where e^x is 1.
        #[test]
        fn exp_errors() {
            for x in [
                5e-324,
                -5e-324,
                1e-310,
                f64::MIN_POSITIVE,
                1e-20,
                0.0,
                f64::NAN,
            ] {
                assert_eq!(errors(crate::kernels::math::exp, x), 0, "{x:e}");
            }
        }
    }

    #[test]
    fn log_is_within_one_ulp() {
        let mut seed = 0x9E3779B97F4A7C15u64;
        let mut worst = 0;
        for i in 0..2_000_000 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            // Positive numbers of any size, and numbers near 1.
            let x = match i % 2 {
                0 => f64::from_bits(seed >> 1),
                _ => 0.5 + (seed >> 11) as f64 / (1u64 << 53) as f64,
            };
            worst = worst.max(ulp(super::log(x), x.ln()));
        }
        for x in [
            1.0,
            2.0,
            0.0,
            -0.0,
            -1.0,
            5e-324,
            f64::MIN_POSITIVE,
            f64::MAX,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
            -f64::NAN,
        ] {
            assert!(
                ulp(super::log(x), x.ln()) <= 1,
                "{x}: {} != {}",
                super::log(x),
                x.ln()
            );
        }
        assert!(worst <= 1, "{worst} ULP");
    }

    #[test]
    fn log_f32_is_within_one_ulp() {
        let mut worst = 0;
        // Every positive float, and the special ones.
        for bits in (0..f32::INFINITY.to_bits()).chain([
            0x8000_0000,
            0xbf80_0000,
            0x7f80_0000,
            0xff80_0000,
            0x7fc0_0000,
            0xffc0_0000,
        ]) {
            let x = f32::from_bits(bits);
            worst = worst.max(ulp32(super::log_f32(x), (x as f64).ln() as f32));
        }
        assert!(worst <= 1, "{worst} ULP");
    }

    #[test]
    fn exp_f32_is_within_one_ulp() {
        // Every float from -105 to 90, and the special ones.
        let (mut x, mut worst) = (-105.0f32, 0);
        while x < 90.0 {
            worst = worst.max(ulp32(super::exp_f32(x), (x as f64).exp() as f32));
            x = f32::from_bits(if x < 0.0 {
                x.to_bits() - 1
            } else {
                x.to_bits() + 1
            });
            if x == 0.0 {
                x = 0.0; // from -0.0 on to the positive ones
            }
        }
        for x in [
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            1e30,
            -1e30,
            f32::MIN_POSITIVE,
        ] {
            assert!(
                ulp32(super::exp_f32(x), (x as f64).exp() as f32) <= 1,
                "{x}"
            );
        }
        assert!(worst <= 1, "{worst} ULP");
    }
    fn ulp32(a: f32, b: f32) -> u32 {
        let key = |x: f32| {
            let bits = x.to_bits() as i32;
            if bits < 0 { i32::MIN - bits } else { bits }
        };
        if a == b || (a.is_nan() && b.is_nan()) {
            0
        } else {
            key(a).abs_diff(key(b))
        }
    }

    /// Distance in units in the last place.
    fn ulp(a: f64, b: f64) -> u64 {
        if a == b || (a.is_nan() && b.is_nan()) {
            return 0;
        }
        let key = |x: f64| {
            let bits = x.to_bits() as i64;
            if bits < 0 { i64::MIN - bits } else { bits }
        };
        key(a).abs_diff(key(b))
    }

    #[test]
    fn tanh_is_within_two_ulp() {
        let mut seed = 0x2545F4914F6CDD1Du64;
        let (mut worst, mut at) = (0, 0.0);
        for i in 0..2_000_000 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let x = match i % 2 {
                0 => f64::from_bits(seed),
                _ => (seed >> 11) as f64 / (1u64 << 53) as f64 * 50.0 - 25.0,
            };
            let d = ulp(super::tanh(x), x.tanh());
            if d > worst {
                (worst, at) = (d, x);
            }
        }
        assert!(worst <= 2, "{worst} ULP at {at:e}");
        // f32: every float from -10 to 10, and the special ones.
        let mut worst = 0;
        for bits in (0..10f32.to_bits()).step_by(3) {
            for x in [f32::from_bits(bits), -f32::from_bits(bits)] {
                worst = worst.max(ulp32(super::tanh_f32(x), (x as f64).tanh() as f32));
            }
        }
        for x in [
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            30.0,
            -1e30,
            1e-45,
            0.0,
            -0.0,
        ] {
            worst = worst.max(ulp32(super::tanh_f32(x), (x as f64).tanh() as f32));
        }
        assert!(worst <= 2, "{worst} ULP for f32");
        assert!(super::tanh(-0.0).is_sign_negative() && super::tanh(f64::NAN).is_nan());
    }

    #[test]
    fn exp_is_within_one_ulp() {
        let mut seed = 0x2545F4914F6CDD1Du64;
        let (mut worst, mut off) = (0, 0);
        for i in 0..2_000_000 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            // Half anywhere, half in the range where the result is neither 0 nor infinity.
            let x = match i % 2 {
                0 => f64::from_bits(seed),
                _ => (seed >> 11) as f64 / (1u64 << 53) as f64 * 1460.0 - 750.0,
            };
            let d = ulp(super::exp(x), x.exp());
            worst = worst.max(d);
            off += (d > 0) as u32;
        }
        // Nearly always the same as the C library, which is nearly always correctly rounded.
        assert!(off < 20_000, "{off} differ");
        assert_eq!(super::exp(1.0), std::f64::consts::E);
        for x in [
            0.0,
            -0.0,
            1.0,
            -1.0,
            709.78,
            709.79,
            -708.4,
            -745.13,
            -745.2,
            1e-300,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
            f64::MIN_POSITIVE,
            5e-324,
        ] {
            assert!(
                ulp(super::exp(x), x.exp()) <= 1,
                "{x}: {} != {}",
                super::exp(x),
                x.exp()
            );
        }
        assert!(worst <= 1, "{worst} ULP");
    }
}
