use numers::{
    Array, Complex, Norm, angle, conj, fft, fft2, fftfreq, fftn, fftshift, hfft, ifft, ifft2,
    ifftn, ifftshift, ihfft, imag, irfft, irfft2, irfftn, iscomplex, isreal, real, real_if_close,
    rfft, rfft2, rfftfreq, rfftn, sort_complex,
};

fn c(re: f64, im: f64) -> Complex<f64> {
    Complex::new(re, im)
}

fn approx_eq(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol
}

fn approx_c(a: Complex<f64>, b: Complex<f64>, tol: f64) -> bool {
    approx_eq(a.re, b.re, tol) && approx_eq(a.im, b.im, tol)
}

#[test]
fn complex_basic_operations() {
    let arr = Array::from_vec(
        vec![
            c(1.0, 2.0),
            c(-0.0, 0.0),
            c(-1.0, -0.0),
            c(0.0, 1.0),
            c(3.0, 0.0),
        ],
        &[5],
    )
    .unwrap();

    assert_eq!(real(&arr).as_slice(), &[1.0, -0.0, -1.0, 0.0, 3.0]);
    assert_eq!(imag(&arr).as_slice(), &[2.0, 0.0, -0.0, 1.0, 0.0]);

    let conj_arr = conj(&arr);
    assert_eq!(conj_arr.as_slice()[0], c(1.0, -2.0));
    assert!(conj_arr.as_slice()[1].im.is_sign_negative());

    assert_eq!(
        iscomplex(&arr).as_slice(),
        &[true, false, false, true, false]
    );
    assert_eq!(isreal(&arr).as_slice(), &[false, true, true, false, true]);

    let ang = angle(&arr, false);
    assert!(approx_eq(ang.as_slice()[1], std::f64::consts::PI, 1e-15));
    assert!(approx_eq(ang.as_slice()[2], -std::f64::consts::PI, 1e-15));
    assert!(approx_eq(
        ang.as_slice()[3],
        std::f64::consts::FRAC_PI_2,
        1e-15
    ));

    let ang_deg = angle(&arr, true);
    assert!(approx_eq(ang_deg.as_slice()[3], 90.0, 1e-13));

    let close = Array::from_vec(vec![c(1.0, 1e-15), c(2.0, -1e-15)], &[2]).unwrap();
    assert_eq!(
        real_if_close(&close, 100.0).unwrap().as_slice(),
        &[1.0, 2.0]
    );
    assert!(real_if_close(&arr, 100.0).is_err());

    let unsorted = Array::from_vec(
        vec![
            c(1.0, f64::NAN),
            c(f64::NAN, 1.0),
            c(2.0, 0.0),
            c(1.0, 2.0),
            c(1.0, -2.0),
            c(f64::NAN, f64::NAN),
        ],
        &[6],
    )
    .unwrap();
    let sorted = sort_complex(&unsorted).unwrap();
    let s = sorted.as_slice();
    assert_eq!(s[0], c(1.0, -2.0));
    assert_eq!(s[1], c(1.0, 2.0));
    assert_eq!(s[2], c(2.0, 0.0));
    assert_eq!(s[3].re, 1.0);
    assert!(s[3].im.is_nan());
    assert!(s[4].re.is_nan() && s[4].im == 1.0);
    assert!(s[5].re.is_nan() && s[5].im.is_nan());
}

#[test]
fn fft_1d_power_of_two_odd_and_prime() {
    for len in [1, 2, 3, 4, 5, 7, 8, 11, 13, 16, 17] {
        let input: Vec<Complex<f64>> = (0..len)
            .map(|i| c((i as f64) * 0.5 - 1.0, ((i * 3) as f64).sin()))
            .collect();
        let a = Array::from_vec(input.clone(), &[len]).unwrap();

        for norm in [Norm::Backward, Norm::Ortho, Norm::Forward] {
            let f = fft(&a, None, -1, norm).unwrap();
            let inv = ifft(&f, None, -1, norm).unwrap();
            for (got, want) in inv.as_slice().iter().zip(&input) {
                assert!(
                    approx_c(*got, *want, 1e-11),
                    "len={len} norm={norm:?}: {got:?} != {want:?}"
                );
            }
        }
    }

    // Pad & crop with `n`.
    let a = Array::from_vec(vec![c(1.0, 0.0), c(2.0, 0.0), c(3.0, 0.0)], &[3]).unwrap();
    let padded = fft(&a, Some(5), -1, Norm::Backward).unwrap();
    assert_eq!(padded.shape(), &[5]);
    assert!(approx_c(padded.as_slice()[0], c(6.0, 0.0), 1e-12));

    let cropped = fft(&a, Some(2), -1, Norm::Backward).unwrap();
    assert_eq!(cropped.shape(), &[2]);
    assert!(approx_c(cropped.as_slice()[0], c(3.0, 0.0), 1e-12));
    assert!(approx_c(cropped.as_slice()[1], c(-1.0, 0.0), 1e-12));
}

#[test]
fn fft_2d_3d_real_and_hermitian() {
    // 2-D and 3-D round-trip
    let data2: Vec<Complex<f64>> = (0..15).map(|i| c(i as f64, -(i as f64) * 0.25)).collect();
    let a2 = Array::from_vec(data2.clone(), &[3, 5]).unwrap();
    let f2 = fft2(&a2, None, None, Norm::Ortho).unwrap();
    let r2 = ifft2(&f2, None, None, Norm::Ortho).unwrap();
    for (g, w) in r2.as_slice().iter().zip(&data2) {
        assert!(approx_c(*g, *w, 1e-11));
    }

    let data3: Vec<Complex<f64>> = (0..24)
        .map(|i| c((i as f64).cos(), i as f64 * 0.1))
        .collect();
    let a3 = Array::from_vec(data3.clone(), &[2, 3, 4]).unwrap();
    let f3 = fftn(&a3, None, None, Norm::Forward).unwrap();
    let r3 = ifftn(&f3, None, None, Norm::Forward).unwrap();
    for (g, w) in r3.as_slice().iter().zip(&data3) {
        assert!(approx_c(*g, *w, 1e-11));
    }

    // Real 1-D, 2-D, 3-D rfft / irfft (even & odd last axis)
    for cols in [4, 5, 7, 8] {
        let rdata: Vec<f64> = (0..3 * cols).map(|i| (i as f64) * 0.3 - 1.5).collect();
        let ra = Array::from_vec(rdata.clone(), &[3, cols]).unwrap();
        let rf = rfft(&ra, None, -1, Norm::Backward).unwrap();
        assert_eq!(rf.shape(), &[3, cols / 2 + 1]);
        let rr = irfft(&rf, Some(cols), -1, Norm::Backward).unwrap();
        assert_eq!(rr.shape(), &[3, cols]);
        for (g, w) in rr.as_slice().iter().zip(&rdata) {
            assert!(approx_eq(*g, *w, 1e-11));
        }

        let rf2 = rfft2(&ra, None, None, Norm::Ortho).unwrap();
        let rr2 = irfft2(&rf2, Some(&[3, cols]), None, Norm::Ortho).unwrap();
        for (g, w) in rr2.as_slice().iter().zip(&rdata) {
            assert!(approx_eq(*g, *w, 1e-11));
        }
    }

    let r3_data: Vec<f64> = (0..30).map(|i| i as f64 * 0.2).collect();
    let ra3 = Array::from_vec(r3_data.clone(), &[2, 3, 5]).unwrap();
    let rf3 = rfftn(&ra3, None, None, Norm::Backward).unwrap();
    assert_eq!(rf3.shape(), &[2, 3, 3]);
    let rr3 = irfftn(&rf3, Some(&[2, 3, 5]), None, Norm::Backward).unwrap();
    for (g, w) in rr3.as_slice().iter().zip(&r3_data) {
        assert!(approx_eq(*g, *w, 1e-11));
    }

    // hfft / ihfft round-trip
    let sig = Array::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0], &[5]).unwrap();
    let hspec = ihfft(&sig, None, -1, Norm::Ortho).unwrap();
    let rec = hfft(&hspec, Some(5), -1, Norm::Ortho).unwrap();
    for (g, w) in rec.as_slice().iter().zip(sig.as_slice()) {
        assert!(approx_eq(*g, *w, 1e-11));
    }
}

#[test]
fn fft_f32_and_freq_shift() {
    let a = Array::from_vec(
        vec![
            Complex::new(1.0f32, 0.0),
            Complex::new(2.0, -1.0),
            Complex::new(0.0, 3.0),
            Complex::new(-1.0, 0.5),
            Complex::new(4.0, -2.0),
        ],
        &[5],
    )
    .unwrap();
    let f = fft(&a, None, -1, Norm::Backward).unwrap();
    let inv = ifft(&f, None, -1, Norm::Backward).unwrap();
    for (g, w) in inv.as_slice().iter().zip(a.as_slice()) {
        assert!((g.re - w.re).abs() < 1e-5 && (g.im - w.im).abs() < 1e-5);
    }

    assert_eq!(fftfreq(4, 0.5).unwrap().as_slice(), &[0.0, 0.5, -1.0, -0.5]);
    assert_eq!(
        fftfreq(5, 0.5).unwrap().as_slice(),
        &[0.0, 0.4, 0.8, -0.8, -0.4]
    );
    assert_eq!(rfftfreq(5, 0.5).unwrap().as_slice(), &[0.0, 0.4, 0.8]);

    let grid = Array::from_vec(vec![0, 1, 2, 3, 4, 5], &[2, 3]).unwrap();
    let shifted = fftshift(&grid, None).unwrap();
    assert_eq!(shifted.as_slice(), &[5, 3, 4, 2, 0, 1]);
    let unshifted = ifftshift(&shifted, None).unwrap();
    assert_eq!(unshifted.as_slice(), grid.as_slice());
}
