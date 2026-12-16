//! `.npy` files against the ones `numpy.save` wrote: tests/data/npy/gen.py.

use numers::{Array, Complex, DType, NpyError, Order, RawBool, read_npy, write_npy};

fn fixture(name: &str) -> Vec<u8> {
    let path = format!("{}/tests/data/npy/{name}.npy", env!("CARGO_MANIFEST_DIR"));
    std::fs::read(&path).unwrap_or_else(|e| panic!("{path}: {e}"))
}

fn read(name: &str) -> Array {
    read_npy(&mut fixture(name).as_slice()).unwrap()
}

fn written(a: &Array) -> Vec<u8> {
    let mut out = Vec::new();
    write_npy(&mut out, a).unwrap();
    out
}

/// Reads the fixture, checks it holds `want`, and that writing `want` gives the same bytes.
fn same(name: &str, want: &Array) {
    let got = read(name);
    assert_eq!(got.dtype(), want.dtype(), "{name}");
    assert_eq!(got.shape(), want.shape(), "{name}");
    assert_eq!(
        written(&got),
        fixture(name),
        "{name}: read and written again"
    );
    assert_eq!(written(want), fixture(name), "{name}: written");
}

fn k() -> impl Iterator<Item = i64> {
    0..12
}

fn signed<T: numers::Item>(f: impl Fn(i64) -> T) -> Array {
    Array::from_vec(k().map(|k| f(k * 3 - 5)).collect(), &[3, 4]).unwrap()
}

fn unsigned<T: numers::Item>(f: impl Fn(i64) -> T) -> Array {
    Array::from_vec(k().map(|k| f(k * 3)).collect(), &[3, 4]).unwrap()
}

fn floats() -> Vec<f64> {
    k().map(|k| k as f64 / 2.0 - 2.0).collect()
}

fn complex() -> Vec<Complex<f64>> {
    k().map(|k| Complex::new(k as f64 / 2.0 - 2.0, -k as f64))
        .collect()
}

#[test]
fn every_dtype() {
    let b: Vec<_> = k().map(|k| RawBool(u8::from(k % 3 == 0))).collect();
    same("b1", &Array::from_vec(b, &[12]).unwrap());
    same("i1", &signed(|x| x as i8));
    same("i2", &signed(|x| x as i16));
    same("i4", &signed(|x| x as i32));
    same("i8", &signed(|x| x));
    same("u1", &unsigned(|x| x as u8));
    same("u2", &unsigned(|x| x as u16));
    same("u4", &unsigned(|x| x as u32));
    same("u8", &unsigned(|x| x as u64));
    let f32s: Vec<_> = floats().iter().map(|&x| x as f32).collect();
    same("f4", &Array::from_vec(f32s, &[3, 4]).unwrap());
    same("f8", &Array::from_vec(floats(), &[3, 4]).unwrap());
    let c64: Vec<_> = complex()
        .iter()
        .map(|c| Complex::new(c.re as f32, c.im as f32))
        .collect();
    same("c8", &Array::from_vec(c64, &[3, 4]).unwrap());
    same("c16", &Array::from_vec(complex(), &[3, 4]).unwrap());
    assert_eq!(read("f8").to_vec::<f64>().unwrap(), floats());
    assert_eq!(read("c16").to_vec::<Complex<f64>>().unwrap(), complex());
    assert_eq!(read("i2").to_vec::<i16>().unwrap()[0], -5);
}

#[test]
fn layouts() {
    let c = Array::from_vec(floats(), &[3, 4]).unwrap();
    // F order, no copy: the transpose of a C-ordered 4x3.
    let col_major: Vec<_> = (0..12).map(|i| floats()[(i % 3) * 4 + i / 3]).collect();
    let f = Array::from_vec(col_major, &[4, 3]).unwrap().t();
    assert!(f.is_f_contiguous() && !f.is_c_contiguous());
    same("f8_fortran", &f);
    let back = read("f8_fortran");
    assert!(back.is_f_contiguous() && !back.is_c_contiguous());
    assert_eq!(back.to_vec::<f64>().unwrap(), floats());

    let strided = c.slice(1, 0, 2, 2).unwrap(); // c[:, ::2]
    same("f8_strided", &strided);
    assert_eq!(
        read("f8_strided").to_vec::<f64>().unwrap(),
        strided.to_vec::<f64>().unwrap()
    );

    same("f8_0d", &Array::from_vec(vec![3.5f64], &[]).unwrap());
    same(
        "f8_empty",
        &Array::zeros(DType::F64, &[0, 5], Order::C).unwrap(),
    );
    same(
        "u1_empty_wide",
        &Array::zeros(DType::U8, &[123456, 0], Order::C).unwrap(),
    );
    // NumPy cannot make this shape (the product overflows), but numers can: its header ends exactly
    // on 64 bytes, so a whole 64 bytes of padding follow, not none.
    let shape = [0, 100_000_000, 1_000_000_000, 1_000_000_000, 1, 1];
    let pad64 = written(&Array::zeros(DType::U8, &shape, Order::C).unwrap());
    assert_eq!(pad64.len(), 192);
    assert!(pad64.ends_with(&[[b' '; 64].as_slice(), b"\n"].concat()));
    same(
        "f8_6d",
        &Array::zeros(DType::F64, &[1, 2, 1, 2, 1, 2], Order::C).unwrap(),
    );
}

#[test]
fn big_endian_and_later_versions() {
    let f8 = read("f8_be");
    assert_eq!(f8.dtype(), DType::F64);
    assert_eq!(f8.to_vec::<f64>().unwrap(), floats());
    assert_eq!(written(&f8), fixture("f8"));
    assert_eq!(
        read("i4_be").to_vec::<i32>().unwrap(),
        signed(|x| x as i32).to_vec::<i32>().unwrap()
    );
    assert_eq!(read("c16_be").to_vec::<Complex<f64>>().unwrap(), complex());
    let f = read("f8_fortran_be");
    assert!(f.is_f_contiguous() && !f.is_c_contiguous());
    assert_eq!(f.to_vec::<f64>().unwrap(), floats());
    for v in ["f8_v2", "f8_v3"] {
        assert_eq!(written(&read(v)), fixture("f8"), "{v}");
    }
}

#[test]
fn errors() {
    let err = |bytes: &[u8]| read_npy(&mut &bytes[..]).unwrap_err();
    let mut file = fixture("f8");
    assert!(matches!(err(b"\x93NUMPZ\x01\x00"), NpyError::BadMagic));
    file[6] = 4;
    assert!(matches!(err(&file), NpyError::UnsupportedVersion(4, 0)));
    let file = fixture("f8");
    assert!(matches!(err(&file[..file.len() - 1]), NpyError::Io(_)));
    assert!(matches!(err(&file[..100]), NpyError::Io(_)));
    assert_eq!(read("f8_9d").ndim(), 9);

    let with_header = |h: &str| {
        let mut f = b"\x93NUMPY\x01\x00".to_vec();
        f.extend((h.len() as u16).to_le_bytes());
        f.extend(h.bytes());
        f.extend([0; 8]);
        err(&f)
    };
    let shape65 = vec!["1"; 65].join(", ");
    let h65 = format!("{{'descr': '<f8', 'fortran_order': False, 'shape': ({shape65},), }}\n");
    assert!(matches!(
        with_header(&h65),
        NpyError::Array(numers::Error::TooManyDims(65))
    ));
    let h = "{'descr': '<f2', 'fortran_order': False, 'shape': (1,), }\n";
    assert!(matches!(with_header(h), NpyError::UnsupportedDtype(d) if d == "<f2"));
    let h = "{'descr': [('a', '<f8')], 'fortran_order': False, 'shape': (1,), }\n";
    assert!(matches!(with_header(h), NpyError::UnsupportedDtype(_)));
    for h in [
        "{'descr': '<f8', 'fortran_order': False}",
        "{'descr': '<f8', 'fortran_order': 0, 'shape': (1,)}",
        "{'descr': '<f8', 'fortran_order': False, 'shape': (1)}",
        "{'descr': '<f8', 'descr': '<f8', 'fortran_order': False, 'shape': (1,)}",
        "{'descr': '<f8', 'fortran_order': False, 'shape': (1,), 'x': 1}",
        "{'descr': '<f8', 'fortran_order': False, 'shape': (1,)} x",
        "{'descr': '<f8' 'fortran_order': False, 'shape': (1,)}",
    ] {
        assert!(matches!(with_header(h), NpyError::BadHeader(_)), "{h}");
    }
    // Any key order, double quotes, no trailing comma, Python 2 longs.
    let mut f = b"\x93NUMPY\x01\x00".to_vec();
    let h = "{\"shape\": (2L,), \"fortran_order\": False, \"descr\": \"|u1\"}\n";
    f.extend((h.len() as u16).to_le_bytes());
    f.extend(h.bytes());
    f.extend([7, 9]);
    assert_eq!(
        read_npy(&mut &f[..]).unwrap().to_vec::<u8>().unwrap(),
        [7, 9]
    );

    let opaque = Array::zeros(DType::opaque(16, 8).unwrap(), &[2], Order::C).unwrap();
    assert!(write_npy(&mut Vec::new(), &opaque).is_err());
}
