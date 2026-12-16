use numers::{
    Array, Float, allclose, array_equal, array_equiv, divmod, float_power, fmod, frexp, gcd,
    heaviside, isclose, lcm, ldexp, logaddexp, logaddexp2, modf, nextafter, unwrap_axis,
};

#[test]
fn int_ops_and_bitwise_count() {
    let a = Array::from_vec(vec![-7i8, 7, -128, 0, 20], &[5]).unwrap();
    let b = Array::from_vec(vec![3i8, -3, -1, 0, 30], &[5]).unwrap();
    assert_eq!(fmod(&a, &b).unwrap().as_slice(), &[-1, 1, 0, 0, 20]);
    assert_eq!(gcd(&a, &b).unwrap().as_slice(), &[1, 1, 1, 0, 10]);
    assert_eq!(lcm(&a, &b).unwrap().as_slice(), &[21, 21, -128, 0, 60]);

    let min_pair = Array::from_vec(vec![-128i8], &[1]).unwrap();
    let zero = Array::from_vec(vec![0i8], &[1]).unwrap();
    assert_eq!(gcd(&min_pair, &zero).unwrap().as_slice(), &[-128]);
    assert_eq!(gcd(&min_pair, &min_pair).unwrap().as_slice(), &[-128]);

    let bits = Array::from_vec(vec![-1i8, -128, 0, 127], &[4]).unwrap();
    assert_eq!(bits.bitwise_count().as_slice(), &[1, 1, 0, 7]);

    let (q, r) = divmod(&a, &b).unwrap();
    assert_eq!(q.as_slice(), &[-3, -3, -128, 0, 0]);
    assert_eq!(r.as_slice(), &[2, -2, 0, 0, 20]);
}

#[test]
fn float_ufuncs_and_specials() {
    let x = Array::from_vec(vec![-1.0f64, -0.0, 0.0, 1.0, f64::NAN], &[5]).unwrap();
    let h0 = Array::from_vec(vec![0.5f64], &[1]).unwrap();
    let hv = heaviside(&x, &h0).unwrap();
    assert_eq!(&hv.as_slice()[..4], &[0.0, 0.5, 0.5, 1.0]);
    assert!(hv.as_slice()[4].is_nan());

    let la = logaddexp(
        &Array::from_vec(vec![f64::NEG_INFINITY, f64::INFINITY, 0.0], &[3]).unwrap(),
        &Array::from_vec(vec![f64::NEG_INFINITY, f64::NEG_INFINITY, 0.0], &[3]).unwrap(),
    )
    .unwrap();
    assert_eq!(la.as_slice()[0], f64::NEG_INFINITY);
    assert_eq!(la.as_slice()[1], f64::INFINITY);
    assert!((la.as_slice()[2] - std::f64::consts::LN_2).abs() < 1e-15);

    let la2 = logaddexp2(
        &Array::from_vec(vec![2.0f64, f64::NEG_INFINITY], &[2]).unwrap(),
        &Array::from_vec(vec![2.0f64, 3.0], &[2]).unwrap(),
    )
    .unwrap();
    assert_eq!(la2.as_slice(), &[3.0, 3.0]);

    let na = nextafter(
        &Array::from_vec(vec![0.0f64, 1.0], &[2]).unwrap(),
        &Array::from_vec(vec![-1.0f64, 2.0], &[2]).unwrap(),
    )
    .unwrap();
    assert_eq!(na.as_slice()[0], -5e-324);
    assert_eq!(na.as_slice()[1], 1.0 + f64::EPSILON);

    let sp = Array::from_vec(vec![-0.0f64, 1.0, -1.0, f64::INFINITY, f64::NAN], &[5])
        .unwrap()
        .spacing();
    assert_eq!(sp.as_slice()[0], 5e-324);
    assert!(!sp.as_slice()[0].is_sign_negative());
    assert_eq!(sp.as_slice()[1], f64::EPSILON);
    assert_eq!(sp.as_slice()[2], -f64::EPSILON);
    assert!(sp.as_slice()[3].is_nan() && sp.as_slice()[4].is_nan());

    let fp = float_power(
        &Array::from_vec(vec![2i32, 9], &[2]).unwrap(),
        &Array::from_vec(vec![-1i32, 0], &[2]).unwrap(),
    )
    .unwrap();
    assert_eq!(fp.as_slice(), &[0.5, 1.0]);
}

#[test]
fn ldexp_frexp_modf() {
    let a = Array::from_vec(vec![1.5f64, -0.5, 0.0], &[3]).unwrap();
    let e = Array::from_vec(vec![2i32, 3, 100], &[3]).unwrap();
    assert_eq!(ldexp(&a, &e).unwrap().as_slice(), &[6.0, -4.0, 0.0]);

    let vals =
        Array::from_vec(vec![0.0f64, -0.0, 1.0, -0.5, f64::INFINITY, f64::NAN], &[6]).unwrap();
    let (m, exp) = frexp(&vals);
    let odd = if cfg!(windows) { -1 } else { 0 }; // the C library's exponent for inf and NaN
    assert_eq!(exp.as_slice(), &[0, 0, 1, 0, odd, odd]);
    assert_eq!(m.as_slice()[0], 0.0);
    assert!(m.as_slice()[1] == 0.0 && m.as_slice()[1].is_sign_negative());
    assert_eq!(m.as_slice()[2], 0.5);
    assert_eq!(m.as_slice()[3], -0.5);
    assert_eq!(m.as_slice()[4], f64::INFINITY);
    assert!(m.as_slice()[5].is_nan());

    let mvals = Array::from_vec(vec![-1.5f64, -0.0, f64::NEG_INFINITY, f64::NAN], &[4]).unwrap();
    let (frac, whole) = modf(&mvals);
    assert_eq!(frac.as_slice()[0], -0.5);
    assert_eq!(whole.as_slice()[0], -1.0);
    assert!(frac.as_slice()[1] == 0.0 && frac.as_slice()[1].is_sign_negative());
    assert!(whole.as_slice()[1] == 0.0 && whole.as_slice()[1].is_sign_negative());
    assert!(frac.as_slice()[2] == 0.0 && frac.as_slice()[2].is_sign_negative());
    assert_eq!(whole.as_slice()[2], f64::NEG_INFINITY);
    assert!(frac.as_slice()[3].is_nan() && whole.as_slice()[3].is_nan());
}

#[test]
fn round_nan_to_num_close_and_special_math() {
    let r = Array::from_vec(vec![0.5f64, 1.5, -0.5, 12.345], &[4]).unwrap();
    assert_eq!(r.round(0).as_slice(), &[0.0, 2.0, -0.0, 12.0]);
    assert!(r.round(0).as_slice()[2].is_sign_negative());
    assert_eq!(r.round(2).as_slice()[3], 12.34);

    let ir = Array::from_vec(vec![15i32, 25, -15, -25], &[4]).unwrap();
    assert_eq!(ir.round(-1).as_slice(), &[20, 20, -20, -20]);
    assert_eq!(ir.round(2).as_slice(), &[15, 25, -15, -25]);

    let infs =
        Array::from_vec(vec![f64::INFINITY, f64::NEG_INFINITY, f64::NAN, 1.0], &[4]).unwrap();
    assert_eq!(infs.isposinf().as_slice(), &[true, false, false, false]);
    assert_eq!(infs.isneginf().as_slice(), &[false, true, false, false]);
    assert_eq!(
        infs.nan_to_num(-9.0, f64::MAX_FINITE, f64::MIN_FINITE)
            .as_slice(),
        &[f64::MAX, f64::MIN, -9.0, 1.0]
    );

    let c1 = Array::from_vec(vec![1.0f64, f64::INFINITY, f64::NAN], &[3]).unwrap();
    let c2 = Array::from_vec(vec![1.0 + 1e-9, f64::INFINITY, f64::NAN], &[3]).unwrap();
    assert_eq!(
        isclose(&c1, &c2, 1e-5, 1e-8, false).unwrap().as_slice(),
        &[true, true, false]
    );
    assert!(!allclose(&c1, &c2, 1e-5, 1e-8, false).unwrap());
    assert!(allclose(&c1, &c2, 1e-5, 1e-8, true).unwrap());
    assert!(!array_equal(&c1, &c1, false));
    assert!(array_equal(&c1, &c1, true));
    assert!(array_equiv(
        &Array::from_vec(vec![1, 2], &[2]).unwrap(),
        &Array::from_vec(vec![1, 2, 1, 2], &[2, 2]).unwrap()
    ));

    let s = Array::from_vec(vec![0.0f64, 0.5, 1.0], &[3])
        .unwrap()
        .sinc();
    assert_eq!(s.as_slice()[0], 1.0);
    assert!((s.as_slice()[1] - 2.0 / std::f64::consts::PI).abs() < 1e-15);
    assert!(s.as_slice()[2].abs() < 1e-15);

    let b = Array::from_vec(vec![0.0f64, 1.0, 10.0], &[3]).unwrap().i0();
    assert!((b.as_slice()[0] - 1.0).abs() < 1e-15);
    assert!((b.as_slice()[1] - 1.2660658777520084).abs() < 1e-14);
    assert!((b.as_slice()[2] - 2815.7166284662544).abs() < 1e-10);

    let p = Array::from_vec(vec![0.0f64, 1.0, 2.0, -1.0, 0.0], &[5]).unwrap();
    assert_eq!(p.unwrap(None, 4.0).as_slice(), &[0.0, 1.0, 2.0, 3.0, 4.0]);
    let p2 = Array::from_vec(vec![0.0f64, 1.0, 2.0, -1.5], &[2, 2]).unwrap();
    assert_eq!(
        unwrap_axis(&p2, None, 0, 4.0).unwrap().as_slice(),
        &[0.0, 1.0, 2.0, 2.5]
    );
}
