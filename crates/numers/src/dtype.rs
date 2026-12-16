//! Element types, buffer-protocol metadata, and NumPy-compatible casting/promotion rules.

use std::ffi::{CStr, c_long};
use std::mem::size_of;

use crate::error::{Error, Result};
use crate::kernels::complex::Complex;
use crate::kernels::element::RawBool;

/// Element dtype of an [`crate::Array`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DType {
    Bool,
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    I64,
    U64,
    F32,
    F64,
    C64,
    C128,
    /// Opaque fixed-size elements (e.g. external structured/string/datetime buffers).
    Opaque {
        size: usize,
        align: usize,
    },
}

const LONG_64: bool = size_of::<c_long>() == 8;
/// Native pointer-sized signed integer (`intp`).
pub const INTP: DType = if size_of::<usize>() == 8 {
    DType::I64
} else {
    DType::I32
};
/// Native pointer-sized unsigned integer (`uintp`).
pub const UINTP: DType = if size_of::<usize>() == 8 {
    DType::U64
} else {
    DType::U32
};
const LONG: DType = if LONG_64 { DType::I64 } else { DType::I32 };
const ULONG: DType = if LONG_64 { DType::U64 } else { DType::U32 };

impl DType {
    /// Bytes per element.
    pub const fn size(self) -> usize {
        match self {
            DType::Bool | DType::I8 | DType::U8 => 1,
            DType::I16 | DType::U16 => 2,
            DType::I32 | DType::U32 | DType::F32 => 4,
            DType::I64 | DType::U64 | DType::F64 | DType::C64 => 8,
            DType::C128 => 16,
            DType::Opaque { size, .. } => size,
        }
    }

    /// Required byte alignment.
    pub const fn align(self) -> usize {
        match self {
            DType::C64 => 4,
            DType::C128 => 8,
            DType::Opaque { align, .. } => align,
            other => other.size(),
        }
    }

    /// Canonical NumPy dtype name.
    pub const fn name(self) -> &'static str {
        match self {
            DType::Bool => "bool",
            DType::I8 => "int8",
            DType::U8 => "uint8",
            DType::I16 => "int16",
            DType::U16 => "uint16",
            DType::I32 => "int32",
            DType::U32 => "uint32",
            DType::I64 => "int64",
            DType::U64 => "uint64",
            DType::F32 => "float32",
            DType::F64 => "float64",
            DType::C64 => "complex64",
            DType::C128 => "complex128",
            DType::Opaque { .. } => "void",
        }
    }

    /// One-character NumPy kind code (`b`, `i`, `u`, `f`, `c`, `V`).
    pub const fn kind_char(self) -> char {
        match self {
            DType::Bool => 'b',
            DType::I8 | DType::I16 | DType::I32 | DType::I64 => 'i',
            DType::U8 | DType::U16 | DType::U32 | DType::U64 => 'u',
            DType::F32 | DType::F64 => 'f',
            DType::C64 | DType::C128 => 'c',
            DType::Opaque { .. } => 'V',
        }
    }

    /// One-character NumPy type code (`?`, `b`, `B`, `h`, `H`, `i`, `I`, `l`/`q`, `f`, `d`, `F`, `D`, `V`).
    pub const fn char_code(self) -> char {
        match self {
            DType::Bool => '?',
            DType::I8 => 'b',
            DType::U8 => 'B',
            DType::I16 => 'h',
            DType::U16 => 'H',
            DType::I32 => 'i',
            DType::U32 => 'I',
            DType::I64 => {
                if LONG_64 {
                    'l'
                } else {
                    'q'
                }
            }
            DType::U64 => {
                if LONG_64 {
                    'L'
                } else {
                    'Q'
                }
            }
            DType::F32 => 'f',
            DType::F64 => 'd',
            DType::C64 => 'F',
            DType::C128 => 'D',
            DType::Opaque { .. } => 'V',
        }
    }

    /// NumPy array-interface `typestr` (`"<f8"`, `"|b1"`, `"|V12"`).
    pub fn typestr(self) -> String {
        let le = cfg!(target_endian = "little");
        match self {
            DType::Bool => "|b1".to_string(),
            DType::I8 => "|i1".to_string(),
            DType::U8 => "|u1".to_string(),
            DType::Opaque { size, .. } => format!("|V{size}"),
            _ => {
                let endian = if le { '<' } else { '>' };
                format!("{endian}{}{}", self.kind_char(), self.size())
            }
        }
    }

    /// PEP-3118 buffer-protocol format string (`None` for opaque elements).
    pub const fn buffer_format(self) -> Option<&'static CStr> {
        Some(match self {
            DType::Bool => c"?",
            DType::I8 => c"b",
            DType::U8 => c"B",
            DType::I16 => c"h",
            DType::U16 => c"H",
            DType::I32 => c"i",
            DType::U32 => c"I",
            DType::I64 => {
                if LONG_64 {
                    c"l"
                } else {
                    c"q"
                }
            }
            DType::U64 => {
                if LONG_64 {
                    c"L"
                } else {
                    c"Q"
                }
            }
            DType::F32 => c"f",
            DType::F64 => c"d",
            DType::C64 => c"Zf",
            DType::C128 => c"Zd",
            DType::Opaque { .. } => return None,
        })
    }

    pub const fn is_bool(self) -> bool {
        matches!(self, DType::Bool)
    }

    pub const fn is_signed(self) -> bool {
        matches!(self, DType::I8 | DType::I16 | DType::I32 | DType::I64)
    }

    pub const fn is_unsigned(self) -> bool {
        matches!(self, DType::U8 | DType::U16 | DType::U32 | DType::U64)
    }

    pub const fn is_integer(self) -> bool {
        self.is_signed() || self.is_unsigned()
    }

    pub const fn is_float(self) -> bool {
        matches!(self, DType::F32 | DType::F64)
    }

    pub const fn is_complex(self) -> bool {
        matches!(self, DType::C64 | DType::C128)
    }

    pub const fn is_numeric(self) -> bool {
        !self.is_opaque()
    }

    pub const fn is_opaque(self) -> bool {
        matches!(self, DType::Opaque { .. })
    }

    /// Opaque elements of `size` bytes, aligned to `align` (a power of two, at most [`crate::ALIGN`]).
    pub fn opaque(size: usize, align: usize) -> Result<Self> {
        if !align.is_power_of_two() || align > crate::ALIGN || !size.is_multiple_of(align) {
            return Err(Error::InvalidValue);
        }
        Ok(DType::Opaque { size, align })
    }

    /// Parses a dtype string name (`"float64"`, `"int"`) or type code (`"f8"`, `"<i4"`, `"?"`, `"l"`).
    pub fn parse(s: &str) -> Result<DType> {
        named(s).or_else(|| coded(s)).ok_or(Error::InvalidValue)
    }
}

/// Rust primitive type corresponding to a primitive [`DType`].
pub trait Item: Copy + Send + Sync + 'static {
    const DTYPE: DType;
}

macro_rules! items {
    ($($t:ty => $d:ident),*) => { $(impl Item for $t { const DTYPE: DType = DType::$d; })* };
}
items!(
    RawBool => Bool,
    i8 => I8,
    u8 => U8,
    i16 => I16,
    u16 => U16,
    i32 => I32,
    u32 => U32,
    i64 => I64,
    u64 => U64,
    f32 => F32,
    f64 => F64,
    Complex<f32> => C64,
    Complex<f64> => C128
);

fn named(s: &str) -> Option<DType> {
    Some(match s {
        "bool" | "bool_" => DType::Bool,
        "int8" | "byte" => DType::I8,
        "uint8" | "ubyte" => DType::U8,
        "int16" | "short" => DType::I16,
        "uint16" | "ushort" => DType::U16,
        "int32" | "intc" => DType::I32,
        "uint32" | "uintc" => DType::U32,
        "int64" | "longlong" => DType::I64,
        "uint64" | "ulonglong" => DType::U64,
        "int" | "int_" | "intp" => INTP,
        "uint" | "uintp" => UINTP,
        "long" => LONG,
        "ulong" => ULONG,
        "float32" | "single" => DType::F32,
        "float64" | "double" | "float" => DType::F64,
        "complex64" | "csingle" => DType::C64,
        "complex128" | "cdouble" | "complex" => DType::C128,
        _ => return None,
    })
}

fn coded(s: &str) -> Option<DType> {
    let (order, body) = match s.as_bytes().first() {
        Some(&c @ (b'<' | b'>' | b'=' | b'|')) => (c, &s[1..]),
        _ => (b'=', s),
    };
    let mut chars = body.chars();
    let code = chars.next()?;
    let rest = chars.as_str();
    let dtype = if rest.is_empty() {
        match code {
            '?' => DType::Bool,
            'b' => DType::I8,
            'B' => DType::U8,
            'h' => DType::I16,
            'H' => DType::U16,
            'i' => DType::I32,
            'I' => DType::U32,
            'l' => LONG,
            'L' => ULONG,
            'q' => DType::I64,
            'Q' => DType::U64,
            'n' | 'p' => INTP,
            'N' | 'P' => UINTP,
            'f' => DType::F32,
            'd' => DType::F64,
            'F' => DType::C64,
            'D' => DType::C128,
            _ => return None,
        }
    } else {
        let size: usize = rest
            .trim_start_matches(|c: char| c.is_ascii_whitespace() || c == '\x0b')
            .parse()
            .ok()?;
        match (code, size) {
            ('b', 1) => DType::Bool,
            ('i', 1) => DType::I8,
            ('u', 1) => DType::U8,
            ('i', 2) => DType::I16,
            ('u', 2) => DType::U16,
            ('i', 4) => DType::I32,
            ('u', 4) => DType::U32,
            ('i', 8) => DType::I64,
            ('u', 8) => DType::U64,
            ('f', 4) => DType::F32,
            ('f', 8) => DType::F64,
            ('c', 8) => DType::C64,
            ('c', 16) => DType::C128,
            _ => return None,
        }
    };
    let swapped = if cfg!(target_endian = "little") {
        b'>'
    } else {
        b'<'
    };
    (order != swapped || dtype.size() == 1).then_some(dtype)
}

/// How much [`can_cast`] lets a cast change values, matching NumPy's `casting` argument.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Casting {
    No,
    Equiv,
    Safe,
    SameKind,
    Unsafe,
}

impl Casting {
    pub fn parse(s: &str) -> Result<Self> {
        Ok(match s {
            "no" => Casting::No,
            "equiv" => Casting::Equiv,
            "safe" => Casting::Safe,
            "same_kind" => Casting::SameKind,
            "unsafe" => Casting::Unsafe,
            _ => return Err(Error::InvalidValue),
        })
    }
}

/// An operand for [`result_type`], following NEP 50 weak scalar rules.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Operand {
    Array(DType),
    Int(i128),
    Float(f64),
    Complex,
    Bool,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Kind {
    Bool,
    Unsigned,
    Signed,
    Float,
    Complex,
}

fn kind(d: DType) -> Result<Kind> {
    Ok(match d {
        DType::Bool => Kind::Bool,
        DType::U8 | DType::U16 | DType::U32 | DType::U64 => Kind::Unsigned,
        DType::I8 | DType::I16 | DType::I32 | DType::I64 => Kind::Signed,
        DType::F32 | DType::F64 => Kind::Float,
        DType::C64 | DType::C128 => Kind::Complex,
        DType::Opaque { .. } => return Err(Error::InvalidValue),
    })
}

fn wider(a: DType, b: DType) -> DType {
    if a.size() >= b.size() { a } else { b }
}

/// Smallest type to which both `a` and `b` cast safely (`numpy.promote_types`).
pub fn promote_types(a: DType, b: DType) -> Result<DType> {
    if a == b {
        return Ok(a);
    }
    let (ka, kb) = (kind(a)?, kind(b)?);
    let (lo, hi, klo, khi) = if ka <= kb {
        (a, b, ka, kb)
    } else {
        (b, a, kb, ka)
    };
    Ok(match (klo, khi) {
        (Kind::Bool, _) => hi,
        (_, Kind::Complex) => {
            let real = |d| match d {
                DType::C64 => DType::F32,
                DType::C128 => DType::F64,
                d => d,
            };
            match promote_types(real(lo), real(hi))? {
                DType::F32 => DType::C64,
                _ => DType::C128,
            }
        }
        (Kind::Float, _) => wider(lo, hi),
        (_, Kind::Float) if lo.size() > 2 => DType::F64,
        (_, Kind::Float) => hi,
        _ if klo == khi => wider(lo, hi),
        _ if hi.size() > lo.size() => hi,
        _ => match lo.size() {
            1 => DType::I16,
            2 => DType::I32,
            4 => DType::I64,
            _ => DType::F64,
        },
    })
}

/// Whether `from` can cast to `to` under `casting`.
pub fn can_cast(from: DType, to: DType, casting: Casting) -> bool {
    if from == to {
        return true;
    }
    let (Ok(kf), Ok(kt)) = (kind(from), kind(to)) else {
        return false;
    };
    match casting {
        Casting::No | Casting::Equiv => false,
        Casting::Safe => promote_types(from, to) == Ok(to),
        Casting::SameKind => kf <= kt || promote_types(from, to) == Ok(to),
        Casting::Unsafe => true,
    }
}

fn fits(v: i128, d: DType) -> bool {
    match d {
        DType::I8 => i8::try_from(v).is_ok(),
        DType::U8 => u8::try_from(v).is_ok(),
        DType::I16 => i16::try_from(v).is_ok(),
        DType::U16 => u16::try_from(v).is_ok(),
        DType::I32 => i32::try_from(v).is_ok(),
        DType::U32 => u32::try_from(v).is_ok(),
        DType::I64 => i64::try_from(v).is_ok(),
        DType::U64 => u64::try_from(v).is_ok(),
        DType::F32 | DType::F64 | DType::C64 | DType::C128 => true,
        DType::Bool | DType::Opaque { .. } => false,
    }
}

/// Result dtype under NEP 50 promotion rules.
pub fn result_type(args: &[Operand]) -> Result<DType> {
    let mut strong: Option<DType> = None;
    let mut weak: Option<Kind> = None;
    for &arg in args {
        let d = match arg {
            Operand::Array(d) => d,
            Operand::Bool => DType::Bool,
            Operand::Int(_) => {
                weak = weak.max(Some(Kind::Signed));
                continue;
            }
            Operand::Float(_) => {
                weak = weak.max(Some(Kind::Float));
                continue;
            }
            Operand::Complex => {
                weak = Some(Kind::Complex);
                continue;
            }
        };
        strong = Some(match strong {
            Some(s) => promote_types(s, d)?,
            None => d,
        });
    }
    if let [Operand::Int(v)] = *args {
        return [INTP, DType::I64, DType::U64]
            .into_iter()
            .find(|&d| fits(v, d))
            .ok_or(Error::InvalidValue);
    }
    let out = match (strong, weak) {
        (None, None) => return Err(Error::Empty),
        (Some(s), None) => s,
        (None, Some(Kind::Complex)) => DType::C128,
        (None, Some(Kind::Float)) => DType::F64,
        (None, Some(_)) => INTP,
        (Some(s), Some(w)) => match (kind(s)?, w) {
            (Kind::Bool, Kind::Signed) => INTP,
            (Kind::Bool | Kind::Unsigned | Kind::Signed, Kind::Float) => DType::F64,
            (Kind::Float, Kind::Complex) if s == DType::F32 => DType::C64,
            (Kind::Complex, _) | (_, Kind::Signed) => s,
            (Kind::Float, Kind::Float) => s,
            (_, _) => DType::C128,
        },
    };
    for &arg in args {
        if let Operand::Int(v) = arg
            && !fits(v, out)
        {
            return Err(Error::InvalidValue);
        }
    }
    Ok(out)
}

/// Smallest type holding a scalar value (`numpy.min_scalar_type`).
pub fn min_scalar_type(value: Operand) -> Option<DType> {
    match value {
        Operand::Array(d) => Some(d),
        Operand::Bool => Some(DType::Bool),
        Operand::Int(v) => {
            let types = if v < 0 {
                [DType::I8, DType::I16, DType::I32, DType::I64]
            } else {
                [DType::U8, DType::U16, DType::U32, DType::U64]
            };
            types.into_iter().find(|&d| fits(v, d))
        }
        Operand::Float(v) if !v.is_finite() || v.abs() < 65000.0 => None,
        Operand::Float(v) if v.abs() < 3.4e38 => Some(DType::F32),
        Operand::Float(_) => Some(DType::F64),
        Operand::Complex => None,
    }
}

/// Float or complex type holding values of `dtypes` (`numpy.common_type`).
pub fn common_type(dtypes: &[DType]) -> Result<DType> {
    let mut out: Option<DType> = None;
    for &d in dtypes {
        let d = match kind(d)? {
            Kind::Bool => return Err(Error::InvalidValue),
            Kind::Unsigned | Kind::Signed => DType::F64,
            _ => d,
        };
        out = Some(match out {
            Some(o) => promote_types(o, d)?,
            None => d,
        });
    }
    out.ok_or(Error::Empty)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_and_metadata() {
        assert_eq!(DType::parse("float64").unwrap(), DType::F64);
        assert_eq!(DType::parse("<i4").unwrap(), DType::I32);
        assert_eq!(DType::parse("?").unwrap(), DType::Bool);
        assert_eq!(DType::F64.kind_char(), 'f');
        assert_eq!(DType::F64.buffer_format(), Some(c"d"));
        assert!(
            DType::Opaque { size: 4, align: 4 }
                .buffer_format()
                .is_none()
        );
        assert_eq!(DType::Bool.typestr(), "|b1");
        assert!(DType::parse(">i4").is_err() || cfg!(target_endian = "big"));
    }

    #[test]
    fn promotion_and_casting() {
        assert_eq!(promote_types(DType::I16, DType::F32).unwrap(), DType::F32);
        assert_eq!(promote_types(DType::I32, DType::F32).unwrap(), DType::F64);
        assert_eq!(promote_types(DType::U8, DType::I8).unwrap(), DType::I16);
        assert!(can_cast(DType::F64, DType::F32, Casting::SameKind));
        assert!(!can_cast(DType::F64, DType::F32, Casting::Safe));
        assert!(!can_cast(DType::F32, DType::I32, Casting::SameKind));
    }

    #[test]
    fn nep50_result_types() {
        assert_eq!(
            result_type(&[Operand::Array(DType::F32), Operand::Float(1e300)]).unwrap(),
            DType::F32
        );
        assert_eq!(
            result_type(&[Operand::Array(DType::U8), Operand::Int(200)]).unwrap(),
            DType::U8
        );
        assert!(result_type(&[Operand::Array(DType::I8), Operand::Int(200)]).is_err());
    }
}
