use numers::{Array, Error, average};

fn arr<T>(data: Vec<T>, shape: &[usize]) -> Array<T> {
    Array::from_vec(data, shape).unwrap()
}

#[test]
fn nan_sum_prod_mean_var_std() {
    let nan = f64::NAN;
    let a = arr(vec![1.0, nan, 3.0, nan, 5.0, 7.0], &[2, 3]);
    assert_eq!(a.nansum(), 16.0);
    assert_eq!(a.nansum_axis(0).unwrap().as_slice(), &[1.0, 5.0, 10.0]);
    assert_eq!(a.nansum_axis(1).unwrap().as_slice(), &[4.0, 12.0]);

    assert_eq!(a.nanprod(), 105.0);
    assert_eq!(a.nanprod_axis(0).unwrap().as_slice(), &[1.0, 5.0, 21.0]);
    assert_eq!(a.nanprod_axis(1).unwrap().as_slice(), &[3.0, 35.0]);

    assert_eq!(a.nanmean(), 4.0);
    assert_eq!(a.nanmean_axis(1).unwrap().as_slice(), &[2.0, 6.0]);
    assert_eq!(a.nanvar(0), 5.0);
    assert_eq!(a.nanvar_axis(1, 0).unwrap().as_slice(), &[1.0, 1.0]);
    assert!((a.nanstd(1) - (20.0_f64 / 3.0).sqrt()).abs() < 1e-14);
    assert_eq!(
        a.nanstd_axis(1, 1).unwrap().as_slice(),
        &[2.0_f64.sqrt(), 2.0_f64.sqrt()]
    );

    let all_nan = arr(vec![nan, nan, 1.0, 2.0], &[2, 2]);
    assert_eq!(all_nan.nansum_axis(1).unwrap().as_slice(), &[0.0, 3.0]);
    assert_eq!(all_nan.nanprod_axis(1).unwrap().as_slice(), &[1.0, 2.0]);
    let m = all_nan.nanmean_axis(1).unwrap();
    assert!(m.as_slice()[0].is_nan() && m.as_slice()[1] == 1.5);
    let v = all_nan.nanvar_axis(1, 1).unwrap();
    assert!(v.as_slice()[0].is_nan() && v.as_slice()[1] == 0.5);

    let single = arr(vec![3.0, nan], &[2]);
    assert!(single.nanvar(1).is_nan());
    assert!(single.nanstd(2).is_nan());

    let ints = arr(vec![100_i8, 100, 100], &[3]);
    assert_eq!(ints.nansum(), 300_i64);
    assert_eq!(ints.nanprod(), 1_000_000_i64);
    assert_eq!(ints.nanmean(), 100.0);
}

#[test]
fn nan_min_max_argmin_argmax() {
    let nan = f64::NAN;
    let a = arr(vec![nan, 4.0, 1.0, 4.0, nan, 2.0], &[2, 3]);
    assert_eq!(a.nanmin(), Some(1.0));
    assert_eq!(a.nanmax(), Some(4.0));
    assert_eq!(a.nanargmin(), Some(2));
    assert_eq!(a.nanargmax(), Some(1));

    assert_eq!(a.nanmin_axis(1).unwrap().as_slice(), &[1.0, 2.0]);
    assert_eq!(a.nanmax_axis(1).unwrap().as_slice(), &[4.0, 4.0]);
    assert_eq!(a.nanargmin_axis(1).unwrap().as_slice(), &[2, 2]);
    assert_eq!(a.nanargmax_axis(1).unwrap().as_slice(), &[1, 0]);

    let all_nan = arr(vec![nan, nan], &[2]);
    assert!(all_nan.nanmin().unwrap().is_nan());
    assert!(all_nan.nanmax().unwrap().is_nan());
    assert_eq!(all_nan.nanargmin(), None);
    assert_eq!(all_nan.nanargmax(), None);
    assert_eq!(all_nan.nanargmin_axis(0).unwrap_err(), Error::Empty);

    let empty = arr(Vec::<f64>::new(), &[0, 3]);
    assert_eq!(empty.nanmin(), None);
    assert_eq!(empty.nanmax(), None);
    assert_eq!(empty.nanmin_axis(0).unwrap_err(), Error::Empty);

    // Long array (> 1024) with NaNs in first chunk and extreme in later chunk
    let mut big = vec![nan; 1500];
    big[1200] = -42.0;
    big[1300] = 99.0;
    big[1400] = -42.0;
    let big_arr = arr(big, &[1500]);
    assert_eq!(big_arr.nanmin(), Some(-42.0));
    assert_eq!(big_arr.nanmax(), Some(99.0));
    assert_eq!(big_arr.nanargmin(), Some(1200));
    assert_eq!(big_arr.nanargmax(), Some(1300));
}

#[test]
fn ptp_and_average() {
    let u = arr(vec![10_u8, 2, 250, 100], &[2, 2]);
    assert_eq!(u.ptp(), Some(248));
    assert_eq!(u.ptp_axis(1).unwrap().as_slice(), &[8, 150]);

    let f = arr(vec![1.0, f64::NAN, 5.0, 2.0], &[2, 2]);
    assert!(f.ptp().unwrap().is_nan());
    let p0 = f.ptp_axis(0).unwrap();
    assert_eq!(p0.as_slice()[0], 4.0);
    assert!(p0.as_slice()[1].is_nan());

    let empty = arr(Vec::<i32>::new(), &[0]);
    assert_eq!(empty.ptp(), None);

    let m = arr(vec![1.0, 2.0, 3.0, 4.0], &[2, 2]);
    assert_eq!(m.average(), 2.5);
    assert_eq!(m.average_axis(1).unwrap().as_slice(), &[1.5, 3.5]);

    let w1 = arr(vec![1.0, 3.0], &[2]);
    let (avg, sum) = average(&m, Some(&w1), Some(1)).unwrap();
    assert_eq!(avg.as_slice(), &[1.75, 3.75]);
    assert_eq!(sum.as_slice(), &[4.0, 4.0]);

    let w2 = arr(vec![1_i32, 3, 2, 2], &[2, 2]);
    let (avg2, sum2) = average(&m, Some(&w2), None).unwrap();
    assert_eq!(avg2.as_slice(), &[2.625]);
    assert_eq!(sum2.as_slice(), &[8.0]);

    let zero_w = arr(vec![1.0, -1.0], &[2]);
    assert_eq!(
        average(&m, Some(&zero_w), Some(1)).unwrap_err(),
        Error::Empty
    );
    assert_eq!(
        average(&m, Some(&w1), None).unwrap_err(),
        Error::ShapeMismatch
    );
}

#[test]
fn nan_cumulative_and_array_api_cumulative() {
    let nan = f64::NAN;
    let a = arr(vec![1.0, nan, 2.0, nan, 3.0, 4.0], &[2, 3]);
    assert_eq!(a.nancumsum().as_slice(), &[1.0, 1.0, 3.0, 3.0, 6.0, 10.0]);
    assert_eq!(
        a.nancumsum_axis(1).unwrap().as_slice(),
        &[1.0, 1.0, 3.0, 0.0, 3.0, 7.0]
    );
    assert_eq!(a.nancumprod().as_slice(), &[1.0, 1.0, 2.0, 2.0, 6.0, 24.0]);
    assert_eq!(
        a.nancumprod_axis(1).unwrap().as_slice(),
        &[1.0, 1.0, 2.0, 1.0, 3.0, 12.0]
    );

    let v = arr(vec![1_i32, 2, 3], &[3]);
    assert_eq!(v.cumulative_sum(false).unwrap().as_slice(), &[1, 3, 6]);
    assert_eq!(v.cumulative_sum(true).unwrap().as_slice(), &[0, 1, 3, 6]);
    assert_eq!(v.cumulative_prod(false).unwrap().as_slice(), &[1, 2, 6]);
    assert_eq!(v.cumulative_prod(true).unwrap().as_slice(), &[1, 1, 2, 6]);

    let m = arr(vec![1.0, 2.0, 3.0, 4.0], &[2, 2]);
    assert_eq!(m.cumulative_sum(false).unwrap_err(), Error::ShapeMismatch);
    let cs = m.cumulative_sum_axis(1, true).unwrap();
    assert_eq!(cs.shape(), &[2, 3]);
    assert_eq!(cs.as_slice(), &[0.0, 1.0, 3.0, 0.0, 3.0, 7.0]);
    let cp = m.cumulative_prod_axis(0, true).unwrap();
    assert_eq!(cp.shape(), &[3, 2]);
    assert_eq!(cp.as_slice(), &[1.0, 1.0, 1.0, 2.0, 3.0, 8.0]);

    let e = arr(Vec::<f64>::new(), &[0]);
    let ce = e.cumulative_sum(true).unwrap();
    assert_eq!(ce.shape(), &[1]);
    assert_eq!(ce.as_slice(), &[0.0]);
}

#[test]
fn nan_median_and_quantile() {
    let nan = f64::NAN;
    let a = arr(vec![7.0, nan, 1.0, 3.0, 2.0, nan, 4.0, 6.0], &[2, 4]);
    assert_eq!(a.nanmedian(), 3.5);
    assert_eq!(a.nanmedian_axis(1).unwrap().as_slice(), &[3.0, 4.0]);
    assert_eq!(a.nanquantile(0.25), 2.25);
    assert_eq!(a.nanquantile_axis(0.5, 1).unwrap().as_slice(), &[3.0, 4.0]);

    let all_nan = arr(vec![nan, nan, 2.0, 4.0], &[2, 2]);
    let nm = all_nan.nanmedian_axis(1).unwrap();
    assert!(nm.as_slice()[0].is_nan() && nm.as_slice()[1] == 3.0);
    let nq = all_nan.nanquantile_axis(0.5, 1).unwrap();
    assert!(nq.as_slice()[0].is_nan() && nq.as_slice()[1] == 3.0);

    // Transposed view
    let t = a.view().t();
    assert_eq!(t.nanmedian_axis(0).unwrap().as_slice(), &[3.0, 4.0]);
}
