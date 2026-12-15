//! Functions of floats without branches, so that the compiler runs them on whole vectors.
//!
//! Special inputs (NaN, infinities, out of range) are swapped for harmless ones before the
//! computation and their results put back after it. Otherwise one lane's overflow or underflow
//! would raise a floating point error for the whole vector.

/// `e^x` in the type of `x`.
pub trait Exp {
    fn exp_vector(self) -> Self;
}

impl Exp for f64 {
    #[inline(always)]
    fn exp_vector(self) -> f64 {
        exp(self)
    }
}

impl Exp for f32 {
    #[inline(always)]
    fn exp_vector(self) -> f32 {
        exp_f32(self)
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
    let y = (if special { 0.0 } else { x }).clamp(-746.0, 710.0);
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

#[cfg(test)]
mod tests {
    #[test]
    fn exp_f32_is_within_one_ulp() {
        let ulp = |a: f32, b: f32| {
            let key = |x: f32| {
                let bits = x.to_bits() as i32;
                if bits < 0 { i32::MIN - bits } else { bits }
            };
            if a == b || (a.is_nan() && b.is_nan()) {
                0
            } else {
                key(a).abs_diff(key(b))
            }
        };
        // Every float from -105 to 90, and the special ones.
        let (mut x, mut worst) = (-105.0f32, 0);
        while x < 90.0 {
            worst = worst.max(ulp(super::exp_f32(x), (x as f64).exp() as f32));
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
            assert!(ulp(super::exp_f32(x), (x as f64).exp() as f32) <= 1, "{x}");
        }
        assert!(worst <= 1, "{worst} ULP");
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
