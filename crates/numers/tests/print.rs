//! Printing against NumPy's own output, from tests/data/print_cases.txt.

use numers::{
    Complex, DType, DynArray, FloatMode, Order, PrintOptions, Sign, array_repr, array_str,
};

fn dtype(name: &str) -> DType {
    match name {
        "bool" => DType::Bool,
        "int8" => DType::I8,
        "uint8" => DType::U8,
        "int16" => DType::I16,
        "uint16" => DType::U16,
        "int32" => DType::I32,
        "uint32" => DType::U32,
        "int64" => DType::I64,
        "uint64" => DType::U64,
        "float32" => DType::F32,
        "float64" => DType::F64,
        "complex64" => DType::C64,
        "complex128" => DType::C128,
        v => DType::opaque(v.strip_prefix("|V").unwrap().parse().unwrap(), 1).unwrap(),
    }
}

/// The bytes of `arange(n)` as `d`.
fn arange(d: DType, n: usize) -> Vec<u8> {
    (0..n)
        .flat_map(|i| match d {
            DType::Bool => vec![u8::from(i != 0)],
            DType::I32 => (i as i32).to_le_bytes().to_vec(),
            DType::I64 => (i as i64).to_le_bytes().to_vec(),
            DType::U8 => vec![i as u8],
            DType::F32 => (i as f32).to_le_bytes().to_vec(),
            DType::F64 => (i as f64).to_le_bytes().to_vec(),
            DType::C128 => [(i as f64).to_le_bytes(), 0f64.to_le_bytes()].concat(),
            _ => unimplemented!("{d:?}"),
        })
        .collect()
}

fn unescape(s: &str) -> String {
    let mut out = String::new();
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        out.push(match (c, c == '\\') {
            (_, true) => match chars.next().unwrap() {
                'n' => '\n',
                't' => '\t',
                c => c,
            },
            (c, false) => c,
        });
    }
    out
}

fn options(s: &str) -> PrintOptions {
    let mut o = PrintOptions::default();
    for kv in s.split(';').filter(|kv| !kv.is_empty()) {
        let (k, v) = kv.split_once('=').unwrap();
        match k {
            "precision" => o.precision = v.parse().unwrap(),
            "threshold" => o.threshold = v.parse().unwrap(),
            "edgeitems" => o.edgeitems = v.parse().unwrap(),
            "linewidth" => o.linewidth = v.parse().unwrap(),
            "suppress" => o.suppress = v == "True",
            "nanstr" => o.nanstr = v.into(),
            "infstr" => o.infstr = v.into(),
            "sign" => {
                o.sign = match v {
                    "+" => Sign::Plus,
                    "space" => Sign::Space,
                    _ => Sign::Minus,
                }
            }
            "floatmode" => {
                o.floatmode = match v {
                    "fixed" => FloatMode::Fixed,
                    "unique" => FloatMode::Unique,
                    "maxprec_equal" => FloatMode::MaxPrecEqual,
                    _ => FloatMode::MaxPrec,
                }
            }
            _ => panic!("unknown option {k}"),
        }
    }
    o
}

fn build(d: DType, shape: &[usize], transposed: bool, data: &str) -> DynArray {
    let bytes = match data.strip_prefix("arange:") {
        Some(n) => arange(d, n.parse().unwrap()),
        None => (0..data.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&data[i..i + 2], 16).unwrap())
            .collect(),
    };
    let mut stored = shape.to_vec();
    if transposed {
        stored.reverse();
    }
    let a = DynArray::zeros(d, &stored, Order::C).unwrap();
    assert_eq!(bytes.len(), a.len() * d.size());
    // SAFETY: `a` is new, contiguous and holds exactly `bytes.len()` bytes.
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), a.as_ptr(), bytes.len()) };
    if transposed { a.t() } else { a }
}

#[test]
fn matches_numpy() {
    let cases = include_str!("data/print_cases.txt");
    let mut failures = Vec::new();
    let mut total = 0;
    for line in cases.lines().filter(|l| !l.starts_with('#')) {
        let f: Vec<&str> = line.split('\t').collect();
        let shape: Vec<usize> = f[1]
            .split(',')
            .filter(|s| !s.is_empty())
            .map(|s| s.parse().unwrap())
            .collect();
        let a = build(dtype(f[0]), &shape, f[2] == "t", f[4]);
        let o = options(f[3]);
        for (what, got, want) in [
            ("repr", array_repr(&a, &o), f[5]),
            ("str", array_str(&a, &o), f[6]),
        ] {
            total += 1;
            let want = unescape(want);
            if got != want {
                failures.push(format!(
                    "{what} {} {:?} [{}]:\n  want {want:?}\n  got  {got:?}",
                    f[0], shape, f[3]
                ));
            }
        }
    }
    assert!(total > 1000, "only {total} checks");
    if !failures.is_empty() {
        for m in failures.iter().take(15) {
            eprintln!("{m}");
        }
        panic!("{} of {total} differ from NumPy", failures.len());
    }
}

#[test]
fn views_print_like_copies() {
    let a =
        DynArray::from_vec((0..24).map(|i| i as f64 / 7.0).collect::<Vec<_>>(), &[4, 6]).unwrap();
    let v = a.slice(1, 5, -2, 3).unwrap().t();
    let o = PrintOptions::default();
    assert_eq!(array_repr(&v, &o), array_repr(&v.copy(Order::C), &o));
    let z = DynArray::from_vec(
        vec![Complex {
            re: 1.0f32,
            im: -2.0,
        }],
        &[],
    )
    .unwrap();
    assert_eq!(array_repr(&z, &o), "array(1.-2.j, dtype=complex64)");
    assert_eq!(array_str(&z, &o), "(1-2j)");
}

#[test]
#[should_panic(expected = "legacy")]
fn legacy_is_not_ported() {
    let a = DynArray::from_vec(vec![1i64], &[1]).unwrap();
    array_repr(
        &a,
        &PrintOptions {
            legacy: true,
            ..Default::default()
        },
    );
}
