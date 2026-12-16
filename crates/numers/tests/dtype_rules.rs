//! numers' dtype names and promotion rules against NumPy's, from `data/dtype_rules.txt`, which
//! `data/dtype_rules.py` writes.

use std::ffi::c_long;
use std::mem::size_of;

use numers::{
    Casting, DType, Operand, can_cast, common_type, min_scalar_type, promote_types, result_type,
};

const TYPES: [DType; 13] = [
    DType::Bool,
    DType::I8,
    DType::U8,
    DType::I16,
    DType::U16,
    DType::I32,
    DType::U32,
    DType::I64,
    DType::U64,
    DType::F32,
    DType::F64,
    DType::C64,
    DType::C128,
];

fn dtype(name: &str) -> DType {
    *TYPES
        .iter()
        .find(|d| d.name() == name)
        .unwrap_or_else(|| panic!("{name}"))
}

/// A type name, or "error" / "none" for no type.
fn expected(name: &str) -> Option<DType> {
    (name != "error" && name != "none").then(|| dtype(name))
}

fn operand(s: &str) -> Operand {
    match s {
        "c" => Operand::Complex,
        "true" => Operand::Bool,
        _ => match s.split_once(':') {
            Some(("i", v)) => Operand::Int(v.parse().unwrap()),
            Some(("f", v)) => Operand::Float(v.parse().unwrap()),
            _ => Operand::Array(dtype(s)),
        },
    }
}

fn casting(s: &str) -> Casting {
    match s {
        "no" => Casting::No,
        "equiv" => Casting::Equiv,
        "safe" => Casting::Safe,
        "same_kind" => Casting::SameKind,
        _ => Casting::Unsafe,
    }
}

#[test]
fn matches_numpy() {
    let data = include_str!("data/dtype_rules.txt");
    let mut failures = Vec::new();
    let mut counts = [0; 6];
    for line in data.lines() {
        let f: Vec<&str> = line.split('\t').collect();
        let (got, want) = match f[0] {
            "parse" => {
                counts[0] += 1;
                let mut want = expected(f[2]);
                // Generated where C's long has 64 bits.
                if f[3] == "clong" && size_of::<c_long>() == 4 {
                    want = want.map(|d| {
                        if d == DType::I64 {
                            DType::I32
                        } else {
                            DType::U32
                        }
                    });
                }
                (
                    format!("{:?}", DType::parse(f[1]).ok()),
                    format!("{want:?}"),
                )
            }
            "promote" => {
                counts[1] += 1;
                let got = promote_types(dtype(f[1]), dtype(f[2])).ok();
                (format!("{got:?}"), format!("{:?}", expected(f[3])))
            }
            "cast" => {
                counts[2] += 1;
                let got = can_cast(dtype(f[1]), dtype(f[2]), casting(f[3]));
                (got.to_string(), f[4].to_string())
            }
            "result" => {
                counts[3] += 1;
                let (want, args) = f[1..].split_last().unwrap();
                let args: Vec<Operand> = args.iter().map(|s| operand(s)).collect();
                (
                    format!("{:?}", result_type(&args).ok()),
                    format!("{:?}", expected(want)),
                )
            }
            "min" => {
                counts[4] += 1;
                (
                    format!("{:?}", min_scalar_type(operand(f[1]))),
                    format!("{:?}", expected(f[2])),
                )
            }
            "common" => {
                counts[5] += 1;
                let (want, args) = f[1..].split_last().unwrap();
                let args: Vec<DType> = args.iter().map(|s| dtype(s)).collect();
                (
                    format!("{:?}", common_type(&args).ok()),
                    format!("{:?}", expected(want)),
                )
            }
            other => panic!("unknown row {other}"),
        };
        if got != want {
            failures.push(format!("{line:?}: got {got}, numpy {want}"));
        }
    }
    assert!(counts.iter().all(|&n| n > 0), "{counts:?}");
    assert!(
        failures.is_empty(),
        "{} of {} rows differ:\n{}",
        failures.len(),
        data.lines().count(),
        failures[..failures.len().min(40)].join("\n")
    );
}

#[test]
fn opaque() {
    let v8 = DType::opaque(8, 8).unwrap();
    assert_eq!(promote_types(v8, v8), Ok(v8));
    assert!(promote_types(v8, DType::F64).is_err());
    assert!(can_cast(v8, v8, Casting::No));
    assert!(!can_cast(v8, DType::F64, Casting::Unsafe));
    assert!(result_type(&[Operand::Array(v8), Operand::Int(1)]).is_err());
    assert!(result_type(&[]).is_err());
}
