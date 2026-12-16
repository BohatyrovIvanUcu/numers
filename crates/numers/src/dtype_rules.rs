//! NumPy's names of the element types and its rules for the type of a result.

use std::ffi::c_long;
use std::mem::size_of;

use crate::array::{Error, Result};
use crate::dyn_array::DType::{self, *};

/// `numpy.intp`, the type of positions.
const INTP: DType = if size_of::<usize>() == 8 { I64 } else { I32 };
const UINTP: DType = if size_of::<usize>() == 8 { U64 } else { U32 };
/// C's `long`: 32 bits on Windows, 64 on 64-bit Linux and macOS.
const LONG: DType = if size_of::<c_long>() == 8 { I64 } else { I32 };
const ULONG: DType = if size_of::<c_long>() == 8 { U64 } else { U32 };

impl DType {
    /// The type `numpy.dtype(s)` gives for a string: a name (`"float64"`, `"int"`, `"double"`)
    /// or a code (`"f8"`, `"<i4"`, `"?"`, `"l"`). An error for the types numers does not
    /// have (`"half"`, `"S8"`, `"O"`) and for a byte order other than the native one.
    pub fn parse(s: &str) -> Result<DType> {
        named(s).or_else(|| coded(s)).ok_or(Error::InvalidValue)
    }
}

fn named(s: &str) -> Option<DType> {
    Some(match s {
        "bool" | "bool_" => Bool,
        "int8" | "byte" => I8,
        "uint8" | "ubyte" => U8,
        "int16" | "short" => I16,
        "uint16" | "ushort" => U16,
        "int32" | "intc" => I32,
        "uint32" | "uintc" => U32,
        "int64" | "longlong" => I64,
        "uint64" | "ulonglong" => U64,
        "int" | "int_" | "intp" => INTP,
        "uint" | "uintp" => UINTP,
        "long" => LONG,
        "ulong" => ULONG,
        "float32" | "single" => F32,
        "float64" | "double" | "float" => F64,
        "complex64" | "csingle" => C64,
        "complex128" | "cdouble" | "complex" => C128,
        _ => return None,
    })
}

/// A one-letter code, or a kind and a size in bytes, after an optional byte order.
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
            '?' => Bool,
            'b' => I8,
            'B' => U8,
            'h' => I16,
            'H' => U16,
            'i' => I32,
            'I' => U32,
            'l' => LONG,
            'L' => ULONG,
            'q' => I64,
            'Q' => U64,
            'n' | 'p' => INTP,
            'N' | 'P' => UINTP,
            'f' => F32,
            'd' => F64,
            'F' => C64,
            'D' => C128,
            _ => return None,
        }
    } else {
        // Read as C's strtol reads it: spaces and a sign may come first.
        let size: usize = rest
            .trim_start_matches(|c: char| c.is_ascii_whitespace() || c == '\x0b')
            .parse()
            .ok()?;
        match (code, size) {
            ('b', 1) => Bool,
            ('i', 1) => I8,
            ('u', 1) => U8,
            ('i', 2) => I16,
            ('u', 2) => U16,
            ('i', 4) => I32,
            ('u', 4) => U32,
            ('i', 8) => I64,
            ('u', 8) => U64,
            ('f', 4) => F32,
            ('f', 8) => F64,
            ('c', 8) => C64,
            ('c', 16) => C128,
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

/// How much `can_cast` lets a cast change the values, as NumPy's `casting` argument.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Casting {
    /// Only to the same type.
    No,
    /// Only to the same type in another byte order, which numers does not have: as `No`.
    Equiv,
    /// Only where every value stays as it is.
    Safe,
    /// Safe ones, and to a smaller type of the same kind or a later kind: `float64` to
    /// `float32`, `uint8` to `int8`, but not `float32` to `int64`.
    SameKind,
    /// Any.
    Unsafe,
}

/// An argument of [`result_type`]. Python's numbers are weak (NEP 50): they take the type of the
/// arrays next to them, if it is of their kind or a later one.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Operand {
    /// An array, a NumPy scalar or a dtype.
    Array(DType),
    /// Python's `int`. One that does not fit in `i128` fits in no integer type either.
    Int(i128),
    /// Python's `float`. Its value does not matter: one too large for `float32` gives `inf`.
    Float(f64),
    /// Python's `complex`.
    Complex,
    /// Python's `bool`, as strong as `numpy.bool`.
    Bool,
}

/// Bool < unsigned < signed < float < complex: the order of NumPy's `same_kind` casts.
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
        Bool => Kind::Bool,
        U8 | U16 | U32 | U64 => Kind::Unsigned,
        I8 | I16 | I32 | I64 => Kind::Signed,
        F32 | F64 => Kind::Float,
        C64 | C128 => Kind::Complex,
        Opaque { .. } => return Err(Error::InvalidValue),
    })
}

fn wider(a: DType, b: DType) -> DType {
    if a.size() >= b.size() { a } else { b }
}

/// The smallest type to which both cast safely, as `numpy.promote_types`. An error for opaque
/// types, unless both are the same.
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
                C64 => F32,
                C128 => F64,
                d => d,
            };
            match promote_types(real(lo), real(hi))? {
                F32 => C64,
                _ => C128,
            }
        }
        // Integers of up to 16 bits fit in float32, larger ones need float64.
        (Kind::Float, _) => wider(lo, hi),
        (_, Kind::Float) if lo.size() > 2 => F64,
        (_, Kind::Float) => hi,
        _ if klo == khi => wider(lo, hi),
        // Unsigned and signed: the signed one if it is wider, else a signed one twice as wide.
        _ if hi.size() > lo.size() => hi,
        _ => match lo.size() {
            1 => I16,
            2 => I32,
            4 => I64,
            _ => F64,
        },
    })
}

/// Whether `numpy.can_cast(from, to, casting)` allows it. Opaque types cast only to themselves.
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

/// Whether the Python int `v` converts to `d` without an `OverflowError`.
fn fits(v: i128, d: DType) -> bool {
    match d {
        I8 => i8::try_from(v).is_ok(),
        U8 => u8::try_from(v).is_ok(),
        I16 => i16::try_from(v).is_ok(),
        U16 => u16::try_from(v).is_ok(),
        I32 => i32::try_from(v).is_ok(),
        U32 => u32::try_from(v).is_ok(),
        I64 => i64::try_from(v).is_ok(),
        U64 => u64::try_from(v).is_ok(),
        F32 | F64 | C64 | C128 => true,
        Bool | Opaque { .. } => false,
    }
}

/// The type of the result of an operation on `args`, as `numpy.result_type` under NEP 50.
///
/// `numpy.result_type` itself never looks at the value of a Python int next to an array:
/// `result_type(int8_array, 300)` is `int8`, and only the operation then raises
/// `OverflowError`, as it does for `-1` next to `uint8`, or for `2**63` next to `bool` (which
/// gives `int64`). This returns that error up front: an error if any Python int does not fit in
/// the integer type of the result. A lone Python int gets the first of `intp`, `int64` and
/// `uint64` that holds it, as `numpy.asarray` gives it; NumPy's object type, where none does,
/// is an error too. So is an empty `args`, and an opaque type next to another type.
pub fn result_type(args: &[Operand]) -> Result<DType> {
    let mut strong: Option<DType> = None;
    let mut weak: Option<Kind> = None;
    for &arg in args {
        let d = match arg {
            Operand::Array(d) => d,
            Operand::Bool => Bool,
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
    let out = match (strong, weak) {
        (None, None) => return Err(Error::Empty),
        (Some(s), None) => s,
        (None, Some(_)) if let [Operand::Int(v)] = *args => [INTP, I64, U64]
            .into_iter()
            .find(|&d| fits(v, d))
            .ok_or(Error::InvalidValue)?,
        (None, Some(Kind::Complex)) => C128,
        (None, Some(Kind::Float)) => F64,
        (None, Some(_)) => INTP,
        (Some(s), Some(w)) => match (kind(s)?, w) {
            (Kind::Bool, Kind::Signed) => INTP,
            (Kind::Bool | Kind::Unsigned | Kind::Signed, Kind::Float) => F64,
            (Kind::Float, Kind::Complex) if s == F32 => C64,
            (Kind::Complex, _) | (_, Kind::Signed) => s,
            (Kind::Float, Kind::Float) => s,
            (_, _) => C128,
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

/// The smallest type that holds the value, as `numpy.min_scalar_type`: `uint8` for `200`,
/// `int16` for `-200`, `float32` for `1e10`. `None` where NumPy gives `float16` (any float
/// under 65000 in size, `inf`, `nan`) or the object type (an int beyond 64 bits), which numers
/// does not have, and for `Complex`, whose value is not known. An array gives its own type: as in
/// NumPy for one with dimensions, a 0-d one would count by its value.
pub fn min_scalar_type(value: Operand) -> Option<DType> {
    match value {
        Operand::Array(d) => Some(d),
        Operand::Bool => Some(Bool),
        Operand::Int(v) => {
            let types = if v < 0 {
                [I8, I16, I32, I64]
            } else {
                [U8, U16, U32, U64]
            };
            types.into_iter().find(|&d| fits(v, d))
        }
        Operand::Float(v) if !v.is_finite() || v.abs() < 65000.0 => None,
        Operand::Float(v) if v.abs() < 3.4e38 => Some(F32),
        Operand::Float(_) => Some(F64),
        Operand::Complex => None,
    }
}

/// The float or complex type that holds the values of arrays of `dtypes`, as
/// `numpy.common_type`: integers count as `float64`. An error for `bool` and opaque types, and
/// for no types at all, for which NumPy gives `float16`.
pub fn common_type(dtypes: &[DType]) -> Result<DType> {
    let mut out: Option<DType> = None;
    for &d in dtypes {
        let d = match kind(d)? {
            Kind::Bool => return Err(Error::InvalidValue),
            Kind::Unsigned | Kind::Signed => F64,
            _ => d,
        };
        out = Some(match out {
            Some(o) => promote_types(o, d)?,
            None => d,
        });
    }
    out.ok_or(Error::Empty)
}
