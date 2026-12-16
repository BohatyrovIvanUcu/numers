//! Stack-allocated `Copy` scalar values for 0-d arrays and elementwise operations.

use std::fmt;

use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::kernels::complex::Complex;
use crate::kernels::element::{Cast, RawBool};

/// A typed scalar element stored inline by value (zero heap/Arc allocation).
#[derive(Clone, Copy, Debug)]
pub enum Scalar {
    Bool(bool),
    I8(i8),
    U8(u8),
    I16(i16),
    U16(u16),
    I32(i32),
    U32(u32),
    I64(i64),
    U64(u64),
    F32(f32),
    F64(f64),
    C64(Complex<f32>),
    C128(Complex<f64>),
}

impl Scalar {
    pub const fn dtype(self) -> DType {
        match self {
            Scalar::Bool(_) => DType::Bool,
            Scalar::I8(_) => DType::I8,
            Scalar::U8(_) => DType::U8,
            Scalar::I16(_) => DType::I16,
            Scalar::U16(_) => DType::U16,
            Scalar::I32(_) => DType::I32,
            Scalar::U32(_) => DType::U32,
            Scalar::I64(_) => DType::I64,
            Scalar::U64(_) => DType::U64,
            Scalar::F32(_) => DType::F32,
            Scalar::F64(_) => DType::F64,
            Scalar::C64(_) => DType::C64,
            Scalar::C128(_) => DType::C128,
        }
    }

    pub fn zero(dtype: DType) -> Result<Self> {
        Ok(match dtype {
            DType::Bool => Scalar::Bool(false),
            DType::I8 => Scalar::I8(0),
            DType::U8 => Scalar::U8(0),
            DType::I16 => Scalar::I16(0),
            DType::U16 => Scalar::U16(0),
            DType::I32 => Scalar::I32(0),
            DType::U32 => Scalar::U32(0),
            DType::I64 => Scalar::I64(0),
            DType::U64 => Scalar::U64(0),
            DType::F32 => Scalar::F32(0.0),
            DType::F64 => Scalar::F64(0.0),
            DType::C64 => Scalar::C64(Complex::new(0.0, 0.0)),
            DType::C128 => Scalar::C128(Complex::new(0.0, 0.0)),
            DType::Opaque { .. } => return Err(Error::InvalidValue),
        })
    }

    pub fn one(dtype: DType) -> Result<Self> {
        Ok(match dtype {
            DType::Bool => Scalar::Bool(true),
            DType::I8 => Scalar::I8(1),
            DType::U8 => Scalar::U8(1),
            DType::I16 => Scalar::I16(1),
            DType::U16 => Scalar::U16(1),
            DType::I32 => Scalar::I32(1),
            DType::U32 => Scalar::U32(1),
            DType::I64 => Scalar::I64(1),
            DType::U64 => Scalar::U64(1),
            DType::F32 => Scalar::F32(1.0),
            DType::F64 => Scalar::F64(1.0),
            DType::C64 => Scalar::C64(Complex::new(1.0, 0.0)),
            DType::C128 => Scalar::C128(Complex::new(1.0, 0.0)),
            DType::Opaque { .. } => return Err(Error::InvalidValue),
        })
    }

    /// Reads one element of `dtype` from `ptr`.
    ///
    /// # Safety
    /// `ptr` must point to a valid, aligned, initialized element of `dtype`.
    pub unsafe fn read_from(dtype: DType, ptr: *const u8) -> Result<Self> {
        unsafe {
            Ok(match dtype {
                DType::Bool => Scalar::Bool(bool::from(*ptr.cast::<RawBool>())),
                DType::I8 => Scalar::I8(*ptr.cast::<i8>()),
                DType::U8 => Scalar::U8(*ptr),
                DType::I16 => Scalar::I16(ptr.cast::<i16>().read()),
                DType::U16 => Scalar::U16(ptr.cast::<u16>().read()),
                DType::I32 => Scalar::I32(ptr.cast::<i32>().read()),
                DType::U32 => Scalar::U32(ptr.cast::<u32>().read()),
                DType::I64 => Scalar::I64(ptr.cast::<i64>().read()),
                DType::U64 => Scalar::U64(ptr.cast::<u64>().read()),
                DType::F32 => Scalar::F32(ptr.cast::<f32>().read()),
                DType::F64 => Scalar::F64(ptr.cast::<f64>().read()),
                DType::C64 => Scalar::C64(ptr.cast::<Complex<f32>>().read()),
                DType::C128 => Scalar::C128(ptr.cast::<Complex<f64>>().read()),
                DType::Opaque { .. } => return Err(Error::InvalidValue),
            })
        }
    }

    /// Writes `self` as its exact `dtype` to `ptr`.
    ///
    /// # Safety
    /// `ptr` must be valid for writing `self.dtype().size()` aligned bytes.
    pub unsafe fn write_to(self, ptr: *mut u8) {
        unsafe {
            match self {
                Scalar::Bool(v) => ptr.cast::<RawBool>().write(RawBool::from(v)),
                Scalar::I8(v) => ptr.cast::<i8>().write(v),
                Scalar::U8(v) => ptr.write(v),
                Scalar::I16(v) => ptr.cast::<i16>().write(v),
                Scalar::U16(v) => ptr.cast::<u16>().write(v),
                Scalar::I32(v) => ptr.cast::<i32>().write(v),
                Scalar::U32(v) => ptr.cast::<u32>().write(v),
                Scalar::I64(v) => ptr.cast::<i64>().write(v),
                Scalar::U64(v) => ptr.cast::<u64>().write(v),
                Scalar::F32(v) => ptr.cast::<f32>().write(v),
                Scalar::F64(v) => ptr.cast::<f64>().write(v),
                Scalar::C64(v) => ptr.cast::<Complex<f32>>().write(v),
                Scalar::C128(v) => ptr.cast::<Complex<f64>>().write(v),
            }
        }
    }

    pub fn to_bool(self) -> bool {
        match self {
            Scalar::Bool(v) => v,
            Scalar::I8(v) => v != 0,
            Scalar::U8(v) => v != 0,
            Scalar::I16(v) => v != 0,
            Scalar::U16(v) => v != 0,
            Scalar::I32(v) => v != 0,
            Scalar::U32(v) => v != 0,
            Scalar::I64(v) => v != 0,
            Scalar::U64(v) => v != 0,
            Scalar::F32(v) => v != 0.0,
            Scalar::F64(v) => v != 0.0,
            Scalar::C64(v) => v.re != 0.0 || v.im != 0.0,
            Scalar::C128(v) => v.re != 0.0 || v.im != 0.0,
        }
    }

    pub fn to_f64(self) -> Option<f64> {
        Some(match self {
            Scalar::Bool(v) => f64::from(v),
            Scalar::I8(v) => f64::from(v),
            Scalar::U8(v) => f64::from(v),
            Scalar::I16(v) => f64::from(v),
            Scalar::U16(v) => f64::from(v),
            Scalar::I32(v) => f64::from(v),
            Scalar::U32(v) => f64::from(v),
            Scalar::I64(v) => v as f64,
            Scalar::U64(v) => v as f64,
            Scalar::F32(v) => f64::from(v),
            Scalar::F64(v) => v,
            Scalar::C64(_) | Scalar::C128(_) => return None,
        })
    }

    pub fn to_c128(self) -> Complex<f64> {
        match self {
            Scalar::C64(v) => Complex::new(f64::from(v.re), f64::from(v.im)),
            Scalar::C128(v) => v,
            other => Complex::new(other.to_f64().unwrap_or(0.0), 0.0),
        }
    }

    pub fn to_i64(self) -> Option<i64> {
        Some(match self {
            Scalar::Bool(v) => i64::from(v),
            Scalar::I8(v) => i64::from(v),
            Scalar::U8(v) => i64::from(v),
            Scalar::I16(v) => i64::from(v),
            Scalar::U16(v) => i64::from(v),
            Scalar::I32(v) => i64::from(v),
            Scalar::U32(v) => i64::from(v),
            Scalar::I64(v) => v,
            Scalar::U64(v) => i64::try_from(v).ok()?,
            Scalar::F32(v) => Cast::<i64>::cast(v),
            Scalar::F64(v) => Cast::<i64>::cast(v),
            Scalar::C64(_) | Scalar::C128(_) => return None,
        })
    }

    pub fn is_nan(self) -> bool {
        match self {
            Scalar::F32(v) => v.is_nan(),
            Scalar::F64(v) => v.is_nan(),
            Scalar::C64(v) => v.re.is_nan() || v.im.is_nan(),
            Scalar::C128(v) => v.re.is_nan() || v.im.is_nan(),
            _ => false,
        }
    }

    pub fn is_finite(self) -> bool {
        match self {
            Scalar::F32(v) => v.is_finite(),
            Scalar::F64(v) => v.is_finite(),
            Scalar::C64(v) => v.re.is_finite() && v.im.is_finite(),
            Scalar::C128(v) => v.re.is_finite() && v.im.is_finite(),
            _ => true,
        }
    }

    /// Casts `self` to `to`, checking float-to-integer NaN/Inf/range and complex-to-real.
    pub fn cast_checked(self, to: DType) -> Result<Self> {
        let from = self.dtype();
        if from == to {
            return Ok(self);
        }
        if to.is_opaque() {
            return Err(Error::CastError { from, to });
        }
        if to == DType::Bool {
            return Ok(Scalar::Bool(self.to_bool()));
        }
        if matches!(from, DType::C64 | DType::C128) && !to.is_complex() {
            return Err(Error::CastError { from, to });
        }
        if to.is_complex() {
            let c = self.to_c128();
            return Ok(if to == DType::C64 {
                Scalar::C64(Complex::new(c.re as f32, c.im as f32))
            } else {
                Scalar::C128(c)
            });
        }
        if let Scalar::U64(v) = self {
            return match to {
                DType::I8 => i8::try_from(v)
                    .map(Scalar::I8)
                    .map_err(|_| Error::CastError { from, to }),
                DType::U8 => u8::try_from(v)
                    .map(Scalar::U8)
                    .map_err(|_| Error::CastError { from, to }),
                DType::I16 => i16::try_from(v)
                    .map(Scalar::I16)
                    .map_err(|_| Error::CastError { from, to }),
                DType::U16 => u16::try_from(v)
                    .map(Scalar::U16)
                    .map_err(|_| Error::CastError { from, to }),
                DType::I32 => i32::try_from(v)
                    .map(Scalar::I32)
                    .map_err(|_| Error::CastError { from, to }),
                DType::U32 => u32::try_from(v)
                    .map(Scalar::U32)
                    .map_err(|_| Error::CastError { from, to }),
                DType::I64 => i64::try_from(v)
                    .map(Scalar::I64)
                    .map_err(|_| Error::CastError { from, to }),
                DType::U64 => Ok(Scalar::U64(v)),
                DType::F32 => Ok(Scalar::F32(v as f32)),
                DType::F64 => Ok(Scalar::F64(v as f64)),
                _ => unreachable!(),
            };
        }
        if matches!(self, Scalar::F32(_) | Scalar::F64(_)) {
            let x = self.to_f64().unwrap();
            if to.is_integer() && !x.is_finite() {
                return Err(Error::CastError { from, to });
            }
            if to.is_integer() {
                let fits = match to {
                    DType::I8 => x >= f64::from(i8::MIN) && x <= f64::from(i8::MAX),
                    DType::I16 => x >= f64::from(i16::MIN) && x <= f64::from(i16::MAX),
                    DType::I32 => x >= f64::from(i32::MIN) && x <= f64::from(i32::MAX),
                    DType::I64 => x >= (i64::MIN as f64) && x <= 9223372036854774784.0,
                    DType::U8 => (0.0..=f64::from(u8::MAX)).contains(&x),
                    DType::U16 => (0.0..=f64::from(u16::MAX)).contains(&x),
                    DType::U32 => (0.0..=f64::from(u32::MAX)).contains(&x),
                    DType::U64 => (0.0..=18446744073709549568.0).contains(&x),
                    _ => false,
                };
                if !fits {
                    return Err(Error::CastError { from, to });
                }
            }
            return Ok(match to {
                DType::I8 => Scalar::I8(x as i8),
                DType::U8 => Scalar::U8(x as u8),
                DType::I16 => Scalar::I16(x as i16),
                DType::U16 => Scalar::U16(x as u16),
                DType::I32 => Scalar::I32(x as i32),
                DType::U32 => Scalar::U32(x as u32),
                DType::I64 => Scalar::I64(x as i64),
                DType::U64 => Scalar::U64(x as u64),
                DType::F32 => Scalar::F32(x as f32),
                DType::F64 => Scalar::F64(x),
                _ => unreachable!(),
            });
        }
        let x = self.to_i64().unwrap();
        Ok(match to {
            DType::I8 => Scalar::I8(i8::try_from(x).map_err(|_| Error::CastError { from, to })?),
            DType::U8 => Scalar::U8(u8::try_from(x).map_err(|_| Error::CastError { from, to })?),
            DType::I16 => Scalar::I16(i16::try_from(x).map_err(|_| Error::CastError { from, to })?),
            DType::U16 => Scalar::U16(u16::try_from(x).map_err(|_| Error::CastError { from, to })?),
            DType::I32 => Scalar::I32(i32::try_from(x).map_err(|_| Error::CastError { from, to })?),
            DType::U32 => Scalar::U32(u32::try_from(x).map_err(|_| Error::CastError { from, to })?),
            DType::I64 => Scalar::I64(x),
            DType::U64 => Scalar::U64(u64::try_from(x).map_err(|_| Error::CastError { from, to })?),
            DType::F32 => Scalar::F32(x as f32),
            DType::F64 => Scalar::F64(x as f64),
            _ => unreachable!(),
        })
    }

    /// Unchecked C-style cast (truncates/wraps matching `astype(..., casting="unsafe")`).
    pub fn cast_unsafe(self, to: DType) -> Result<Self> {
        if self.dtype() == to {
            return Ok(self);
        }
        if to.is_opaque() {
            return Err(Error::CastError {
                from: self.dtype(),
                to,
            });
        }
        if to == DType::Bool {
            return Ok(Scalar::Bool(self.to_bool()));
        }
        if to.is_complex() {
            let c = self.to_c128();
            return Ok(if to == DType::C64 {
                Scalar::C64(Complex::new(c.re as f32, c.im as f32))
            } else {
                Scalar::C128(c)
            });
        }
        Ok(match self {
            Scalar::C64(c) => Scalar::F64(f64::from(c.re)).cast_unsafe(to)?,
            Scalar::C128(c) => Scalar::F64(c.re).cast_unsafe(to)?,
            Scalar::Bool(v) => Scalar::I64(i64::from(v)).cast_unsafe(to)?,
            Scalar::I8(v) => Scalar::I64(i64::from(v)).cast_unsafe(to)?,
            Scalar::U8(v) => Scalar::U64(u64::from(v)).cast_unsafe(to)?,
            Scalar::I16(v) => Scalar::I64(i64::from(v)).cast_unsafe(to)?,
            Scalar::U16(v) => Scalar::U64(u64::from(v)).cast_unsafe(to)?,
            Scalar::I32(v) => Scalar::I64(i64::from(v)).cast_unsafe(to)?,
            Scalar::U32(v) => Scalar::U64(u64::from(v)).cast_unsafe(to)?,
            Scalar::I64(v) => match to {
                DType::I8 => Scalar::I8(v as i8),
                DType::U8 => Scalar::U8(v as u8),
                DType::I16 => Scalar::I16(v as i16),
                DType::U16 => Scalar::U16(v as u16),
                DType::I32 => Scalar::I32(v as i32),
                DType::U32 => Scalar::U32(v as u32),
                DType::I64 => Scalar::I64(v),
                DType::U64 => Scalar::U64(v as u64),
                DType::F32 => Scalar::F32(v as f32),
                DType::F64 => Scalar::F64(v as f64),
                _ => unreachable!(),
            },
            Scalar::U64(v) => match to {
                DType::I8 => Scalar::I8(v as i8),
                DType::U8 => Scalar::U8(v as u8),
                DType::I16 => Scalar::I16(v as i16),
                DType::U16 => Scalar::U16(v as u16),
                DType::I32 => Scalar::I32(v as i32),
                DType::U32 => Scalar::U32(v as u32),
                DType::I64 => Scalar::I64(v as i64),
                DType::U64 => Scalar::U64(v),
                DType::F32 => Scalar::F32(v as f32),
                DType::F64 => Scalar::F64(v as f64),
                _ => unreachable!(),
            },
            Scalar::F32(v) => match to {
                DType::I8 => Scalar::I8(Cast::<i8>::cast(v)),
                DType::U8 => Scalar::U8(Cast::<u8>::cast(v)),
                DType::I16 => Scalar::I16(Cast::<i16>::cast(v)),
                DType::U16 => Scalar::U16(Cast::<u16>::cast(v)),
                DType::I32 => Scalar::I32(Cast::<i32>::cast(v)),
                DType::U32 => Scalar::U32(Cast::<u32>::cast(v)),
                DType::I64 => Scalar::I64(Cast::<i64>::cast(v)),
                DType::U64 => Scalar::U64(Cast::<u64>::cast(v)),
                DType::F32 => Scalar::F32(v),
                DType::F64 => Scalar::F64(f64::from(v)),
                _ => unreachable!(),
            },
            Scalar::F64(v) => match to {
                DType::I8 => Scalar::I8(Cast::<i8>::cast(v)),
                DType::U8 => Scalar::U8(Cast::<u8>::cast(v)),
                DType::I16 => Scalar::I16(Cast::<i16>::cast(v)),
                DType::U16 => Scalar::U16(Cast::<u16>::cast(v)),
                DType::I32 => Scalar::I32(Cast::<i32>::cast(v)),
                DType::U32 => Scalar::U32(Cast::<u32>::cast(v)),
                DType::I64 => Scalar::I64(Cast::<i64>::cast(v)),
                DType::U64 => Scalar::U64(Cast::<u64>::cast(v)),
                DType::F32 => Scalar::F32(v as f32),
                DType::F64 => Scalar::F64(v),
                _ => unreachable!(),
            },
        })
    }

    /// Stable bit pattern for Python hashing of numeric scalars.
    pub fn hash_bits(self) -> u64 {
        match self {
            Scalar::Bool(v) => u64::from(v),
            Scalar::I8(v) => v as i64 as u64,
            Scalar::U8(v) => u64::from(v),
            Scalar::I16(v) => v as i64 as u64,
            Scalar::U16(v) => u64::from(v),
            Scalar::I32(v) => v as i64 as u64,
            Scalar::U32(v) => u64::from(v),
            Scalar::I64(v) => v as u64,
            Scalar::U64(v) => v,
            Scalar::F32(v) => {
                let x = if v == 0.0 { 0.0 } else { f64::from(v) };
                x.to_bits()
            }
            Scalar::F64(v) => {
                let x = if v == 0.0 { 0.0 } else { v };
                x.to_bits()
            }
            Scalar::C64(v) => {
                let r = if v.re == 0.0 { 0.0 } else { f64::from(v.re) }.to_bits();
                let i = if v.im == 0.0 { 0.0 } else { f64::from(v.im) }.to_bits();
                r ^ i.rotate_left(19)
            }
            Scalar::C128(v) => {
                let r = if v.re == 0.0 { 0.0 } else { v.re }.to_bits();
                let i = if v.im == 0.0 { 0.0 } else { v.im }.to_bits();
                r ^ i.rotate_left(19)
            }
        }
    }
}

impl PartialEq for Scalar {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Scalar::Bool(a), Scalar::Bool(b)) => a == b,
            (Scalar::I8(a), Scalar::I8(b)) => a == b,
            (Scalar::U8(a), Scalar::U8(b)) => a == b,
            (Scalar::I16(a), Scalar::I16(b)) => a == b,
            (Scalar::U16(a), Scalar::U16(b)) => a == b,
            (Scalar::I32(a), Scalar::I32(b)) => a == b,
            (Scalar::U32(a), Scalar::U32(b)) => a == b,
            (Scalar::I64(a), Scalar::I64(b)) => a == b,
            (Scalar::U64(a), Scalar::U64(b)) => a == b,
            (Scalar::F32(a), Scalar::F32(b)) => a == b,
            (Scalar::F64(a), Scalar::F64(b)) => a == b,
            (Scalar::C64(a), Scalar::C64(b)) => a == b,
            (Scalar::C128(a), Scalar::C128(b)) => a == b,
            (a, b)
                if matches!(a, Scalar::C64(_) | Scalar::C128(_))
                    || matches!(b, Scalar::C64(_) | Scalar::C128(_)) =>
            {
                a.to_c128() == b.to_c128()
            }
            (a, b)
                if matches!(a, Scalar::F32(_) | Scalar::F64(_))
                    || matches!(b, Scalar::F32(_) | Scalar::F64(_)) =>
            {
                a.to_f64() == b.to_f64()
            }
            (a, b) => match (a, b) {
                (Scalar::U64(x), _) => b.to_i64().is_some_and(|y| y >= 0 && *x == y as u64),
                (_, Scalar::U64(y)) => a.to_i64().is_some_and(|x| x >= 0 && x as u64 == *y),
                _ => a.to_i64() == b.to_i64(),
            },
        }
    }
}

impl fmt::Display for Scalar {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Scalar::Bool(v) => write!(f, "{}", if v { "True" } else { "False" }),
            Scalar::I8(v) => write!(f, "{v}"),
            Scalar::U8(v) => write!(f, "{v}"),
            Scalar::I16(v) => write!(f, "{v}"),
            Scalar::U16(v) => write!(f, "{v}"),
            Scalar::I32(v) => write!(f, "{v}"),
            Scalar::U32(v) => write!(f, "{v}"),
            Scalar::I64(v) => write!(f, "{v}"),
            Scalar::U64(v) => write!(f, "{v}"),
            Scalar::F32(v) => write!(f, "{v}"),
            Scalar::F64(v) => write!(f, "{v}"),
            Scalar::C64(v) => write!(f, "({}{:+}j)", v.re, v.im),
            Scalar::C128(v) => write!(f, "({}{:+}j)", v.re, v.im),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_and_casts() {
        let mut buf = [0u64; 2];
        let p = buf.as_mut_ptr().cast::<u8>();
        for s in [
            Scalar::Bool(true),
            Scalar::I8(-42),
            Scalar::U8(200),
            Scalar::I16(-3000),
            Scalar::U16(50000),
            Scalar::I32(-123456),
            Scalar::U32(3_000_000_000),
            Scalar::I64(-9_000_000_000),
            Scalar::U64(18_000_000_000_000),
            Scalar::F32(1.5),
            Scalar::F64(-2.25),
            Scalar::C64(Complex::new(1.0, -2.0)),
            Scalar::C128(Complex::new(3.5, 4.5)),
        ] {
            unsafe {
                s.write_to(p);
                assert_eq!(Scalar::read_from(s.dtype(), p).unwrap(), s);
            }
        }
        assert!(Scalar::F64(f64::NAN).cast_checked(DType::I64).is_err());
        assert!(Scalar::I64(300).cast_checked(DType::U8).is_err());
        assert_eq!(
            Scalar::I64(42).cast_checked(DType::F64).unwrap(),
            Scalar::F64(42.0)
        );
        assert_eq!(
            Scalar::I64(300).cast_unsafe(DType::U8).unwrap(),
            Scalar::U8(44)
        );
    }
}
