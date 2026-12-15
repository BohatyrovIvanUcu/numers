use numers::*;

fn arr<T>(data: Vec<T>, shape: &[usize]) -> Array<T> {
    Array::from_vec(data, shape).unwrap()
}

fn approx_eq(a: &[f64], b: &[f64], tol: f64) {
    assert_eq!(
        a.len(),
        b.len(),
        "length mismatch: {} vs {}",
        a.len(),
        b.len()
    );
    for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
        if x.is_nan() && y.is_nan() {
            continue;
        }
        assert!((x - y).abs() <= tol, "at index {i}: {x} != {y} (tol {tol})");
    }
}

#[test]
fn test_diff_and_ediff1d() {
    let a = arr(vec![1, 2, 4, 7, 0], &[5]);
    assert_eq!(diff(&a, 1, 0).unwrap().as_slice(), &[1, 2, 3, -7]);
    assert_eq!(diff(&a, 2, 0).unwrap().as_slice(), &[1, 1, -10]);
    assert_eq!(diff(&a, 0, 0).unwrap().as_slice(), &[1, 2, 4, 7, 0]);
    assert_eq!(diff(&a, 6, 0).unwrap().shape(), &[0]);

    let m = arr(vec![1, 3, 6, 0, 5, 6], &[2, 3]);
    assert_eq!(diff(&m, 1, 1).unwrap().as_slice(), &[2, 3, 5, 1]);
    assert_eq!(diff(&m, 1, 0).unwrap().as_slice(), &[-1, 2, 0]);

    assert_eq!(ediff1d(&m, None, None).as_slice(), &[2, 3, -6, 5, 1]);
    assert_eq!(
        ediff1d(&a, Some(&[88, 99]), Some(&[-99])).as_slice(),
        &[-99, 1, 2, 3, -7, 88, 99]
    );
}

#[test]
fn test_gradient_and_trapezoid() {
    let f = arr(vec![1.0, 2.0, 4.0, 7.0, 11.0, 16.0], &[6]);
    let g1 = gradient_axis(&f, GradientSpacing::Uniform(1.0), 0, 1).unwrap();
    approx_eq(g1.as_slice(), &[1.0, 1.5, 2.5, 3.5, 4.5, 5.0], 1e-12);

    let g2 = gradient_axis(&f, GradientSpacing::Uniform(2.0), 0, 1).unwrap();
    approx_eq(g2.as_slice(), &[0.5, 0.75, 1.25, 1.75, 2.25, 2.5], 1e-12);

    let x = vec![0.0, 2.0, 3.0, 6.0, 8.0];
    let y = arr(x.iter().map(|&v| v * v).collect(), &[5]);
    let gx = gradient_axis(&y, GradientSpacing::Coords(&x), 0, 2).unwrap();
    approx_eq(gx.as_slice(), &[0.0, 4.0, 6.0, 12.0, 16.0], 1e-12);

    let g_multi = gradient(
        &arr(vec![1.0, 2.0, 6.0, 3.0, 4.0, 5.0], &[2, 3]),
        &[GradientSpacing::Uniform(1.0), GradientSpacing::Uniform(1.0)],
        &[0, 1],
        1,
    )
    .unwrap();
    approx_eq(
        g_multi[0].as_slice(),
        &[2.0, 2.0, -1.0, 2.0, 2.0, -1.0],
        1e-12,
    );
    approx_eq(
        g_multi[1].as_slice(),
        &[1.0, 2.5, 4.0, 1.0, 1.0, 1.0],
        1e-12,
    );

    let ty = arr(vec![1.0, 2.0, 3.0], &[3]);
    let tx = arr(vec![4.0, 6.0, 8.0], &[3]);
    assert_eq!(
        trapezoid(&ty, None::<&Array<f64>>, 1.0, 0)
            .unwrap()
            .as_slice(),
        &[4.0]
    );
    assert_eq!(
        trapezoid(&ty, None::<&Array<f64>>, 2.0, 0)
            .unwrap()
            .as_slice(),
        &[8.0]
    );
    assert_eq!(
        trapezoid(&ty, Some(&tx), 1.0, 0).unwrap().as_slice(),
        &[8.0]
    );
    let ty2 = arr(vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0], &[2, 3]);
    assert_eq!(
        trapezoid(&ty2, None::<&Array<f64>>, 1.0, 1)
            .unwrap()
            .as_slice(),
        &[2.0, 8.0]
    );
}

#[test]
fn test_convolve_correlate_interp() {
    let a = arr(vec![1.0, 2.0, 3.0], &[3]);
    let v = arr(vec![0.0, 1.0, 0.5], &[3]);
    assert_eq!(
        convolve(&a, &v, ConvolveMode::Full).unwrap().as_slice(),
        &[0.0, 1.0, 2.5, 4.0, 1.5]
    );
    assert_eq!(
        convolve(&a, &v, ConvolveMode::Same).unwrap().as_slice(),
        &[1.0, 2.5, 4.0]
    );
    assert_eq!(
        convolve(&a, &v, ConvolveMode::Valid).unwrap().as_slice(),
        &[2.5]
    );

    let c1 = arr(vec![1.0, 2.0], &[2]);
    let c2 = arr(vec![10.0, 20.0, 30.0, 40.0], &[4]);
    assert_eq!(
        correlate(&c1, &c2, ConvolveMode::Valid).unwrap().as_slice(),
        &[110.0, 80.0, 50.0]
    );
    assert_eq!(
        correlate(&c1, &c2, ConvolveMode::Same).unwrap().as_slice(),
        &[110.0, 80.0, 50.0, 20.0]
    );
    assert_eq!(
        correlate(&c1, &c2, ConvolveMode::Full).unwrap().as_slice(),
        &[40.0, 110.0, 80.0, 50.0, 20.0]
    );

    let x = arr(vec![0.0, 1.0, 1.5, 2.72, 3.25, f64::NAN], &[6]);
    let xp = [1.0, 2.0, 3.0];
    let fp = [3.0, 2.0, 0.0];
    let out = interp(&x, &xp, &fp, None, Some(-99.0), None).unwrap();
    approx_eq(
        out.as_slice(),
        &[3.0, 3.0, 2.5, 0.56, -99.0, f64::NAN],
        1e-12,
    );

    let px = arr(vec![-180.0, -170.0, -185.0, 185.0], &[4]);
    let pout = interp(
        &px,
        &[190.0, -190.0, 350.0, -350.0],
        &[5.0, 10.0, 3.0, 4.0],
        None,
        None,
        Some(360.0),
    )
    .unwrap();
    approx_eq(pout.as_slice(), &[7.5, 5.0, 8.75, 6.25], 1e-12);
}

#[test]
fn test_cov_and_corrcoef() {
    let m = arr(vec![0.0, 1.0, 2.0, 2.0, 1.0, 0.0], &[2, 3]);
    let c = cov(&m, None::<&Array<f64>>, true, 1, None, None).unwrap();
    assert_eq!(c.shape(), &[2, 2]);
    approx_eq(c.as_slice(), &[1.0, -1.0, -1.0, 1.0], 1e-12);

    let cc = corrcoef(&m, None::<&Array<f64>>, true).unwrap();
    approx_eq(cc.as_slice(), &[1.0, -1.0, -1.0, 1.0], 1e-12);

    let v = arr(vec![1.0, 2.0, 3.0], &[3]);
    let c1 = cov(&v, None::<&Array<f64>>, true, 1, None, None).unwrap();
    assert_eq!(c1.shape(), &[]);
    approx_eq(c1.as_slice(), &[1.0], 1e-12);
    let cc1 = corrcoef(&v, None::<&Array<f64>>, true).unwrap();
    approx_eq(cc1.as_slice(), &[1.0], 1e-12);
}

#[test]
fn test_digitize_and_histograms() {
    let x = arr(vec![-1.0, 0.0, 1.0, 2.0, 3.0, 4.0], &[6]);
    assert_eq!(
        digitize(&x, &[0.0, 1.0, 2.0, 3.0], false)
            .unwrap()
            .as_slice(),
        &[0, 1, 2, 3, 4, 4]
    );
    assert_eq!(
        digitize(&x, &[3.0, 2.0, 1.0, 0.0], false)
            .unwrap()
            .as_slice(),
        &[4, 3, 2, 1, 0, 0]
    );
    assert_eq!(
        digitize(&x, &[0.0, 1.0, 2.0, 3.0], true)
            .unwrap()
            .as_slice(),
        &[0, 0, 1, 2, 3, 4]
    );

    let d = arr(vec![1.0, 2.0, 3.0, 4.0], &[4]);
    let e = histogram_bin_edges(&d, HistBins::Count(4), None).unwrap();
    approx_eq(e.as_slice(), &[1.0, 1.75, 2.5, 3.25, 4.0], 1e-12);
    let e_auto = histogram_bin_edges(&d, HistBins::Auto, None).unwrap();
    approx_eq(e_auto.as_slice(), &[1.0, 2.0, 3.0, 4.0], 1e-12);

    let (h2, ex, ey) = histogram2d(
        &d,
        &d,
        [HistBins::Count(2), HistBins::Count(2)],
        Some([(0.0, 5.0), (0.0, 5.0)]),
        false,
        None,
    )
    .unwrap();
    assert_eq!(h2.shape(), &[2, 2]);
    assert_eq!(h2.as_slice(), &[2.0, 0.0, 0.0, 2.0]);
    assert_eq!(ex.as_slice(), &[0.0, 2.5, 5.0]);
    assert_eq!(ey.as_slice(), &[0.0, 2.5, 5.0]);

    let (hdd, edges) = histogramdd(
        &[d.view(), d.view()],
        &[HistBins::Count(2), HistBins::Count(2)],
        None,
        true,
        None,
    )
    .unwrap();
    assert_eq!(hdd.shape(), &[2, 2]);
    assert_eq!(edges.len(), 2);
    approx_eq(hdd.as_slice(), &[2.0 / 9.0, 0.0, 0.0, 2.0 / 9.0], 1e-12);
}

#[test]
fn test_lexsort_sets_and_unique() {
    let k1 = arr(vec![1, 2, 1], &[3]);
    let k2 = arr(vec![3, 1, 2], &[3]);
    assert_eq!(
        lexsort(&[k2.view(), k1.view()], 0).unwrap().as_slice(),
        &[2, 0, 1]
    );

    let el = arr(vec![1, 2, 3, 4], &[2, 2]);
    let test_el = arr(vec![2, 4, 6], &[3]);
    assert_eq!(
        isin(&el, &test_el, false, false).as_slice(),
        &[false, true, false, true]
    );
    assert_eq!(
        isin(&el, &test_el, false, true).as_slice(),
        &[true, false, true, false]
    );

    let a1 = arr(vec![1, 2, 3, 2], &[4]);
    let a2 = arr(vec![2, 3, 4], &[3]);
    let (iv, i1, i2) = intersect1d(&a1, &a2, false);
    assert_eq!(iv.as_slice(), &[2, 3]);
    assert_eq!(i1.as_slice(), &[1, 2]);
    assert_eq!(i2.as_slice(), &[0, 1]);
    assert_eq!(union1d(&a1, &a2).as_slice(), &[1, 2, 3, 4]);
    assert_eq!(setdiff1d(&a1, &a2, false).as_slice(), &[1]);
    assert_eq!(setxor1d(&a1, &a2, false).as_slice(), &[1, 4]);

    let u = arr(vec![2, 1, 1, 3], &[2, 2]);
    let ua = unique_all(&u);
    assert_eq!(ua.values.as_slice(), &[1, 2, 3]);
    assert_eq!(ua.indices.as_slice(), &[1, 0, 3]);
    assert_eq!(ua.inverse.as_slice(), &[1, 0, 0, 2]);
    assert_eq!(ua.counts.as_slice(), &[2, 1, 1]);
    let (uc_v, uc_c) = unique_counts(&u);
    assert_eq!(uc_v.as_slice(), &[1, 2, 3]);
    assert_eq!(uc_c.as_slice(), &[2, 1, 1]);
    let (ui_v, ui_i) = unique_inverse(&u);
    assert_eq!(ui_v.as_slice(), &[1, 2, 3]);
    assert_eq!(ui_i.as_slice(), &[1, 0, 0, 2]);
    assert_eq!(unique_values(&u).as_slice(), &[1, 2, 3]);
}
