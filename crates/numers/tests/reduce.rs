use numers::*;

fn arr<T>(data: Vec<T>, shape: &[usize]) -> Array<T> {
    Array::from_vec(data, shape).unwrap()
}

#[test]
fn every_axis_matches_a_naive_loop() {
    let a = arr((0..60).map(|x| (x * 7 % 13) as f64).collect(), &[3, 4, 5]);
    let v = a.view();
    assert_eq!(a.sum(), a.as_slice().iter().sum());
    for (axis, &n) in [3, 4, 5].iter().enumerate() {
        let (sum, max, at) = (a.sum_axis(axis), a.max_axis(axis), a.argmax_axis(axis));
        let (sum, max, at) = (sum.unwrap(), max.unwrap(), at.unwrap());
        for i in 0..sum.shape()[0] {
            for j in 0..sum.shape()[1] {
                let row: Vec<f64> = (0..n)
                    .map(|k| {
                        let mut index = vec![i, j];
                        index.insert(axis, k);
                        *v.get(&index).unwrap()
                    })
                    .collect();
                let best = row.iter().copied().fold(f64::MIN, f64::max);
                assert_eq!(sum.view().get(&[i, j]), Some(&row.iter().sum()));
                assert_eq!(max.view().get(&[i, j]), Some(&best));
                let first = row.iter().position(|&x| x == best).unwrap();
                assert_eq!(at.view().get(&[i, j]), Some(&first));
            }
        }
    }
    let t = v.t();
    assert_eq!(t.sum_axis(0).unwrap().as_slice().len(), 12);
    assert_eq!(t.argmax(), t.map(|x| x).argmax());
}

#[test]
fn pairwise_sums_are_accurate() {
    if cfg!(miri) {
        return; // takes too long
    }
    let a = arr(vec![0.1_f32; 1_000_000], &[1_000_000]);
    assert!((a.sum() - 100_000.0).abs() < 1.0, "{}", a.sum()); // a plain loop gives 100958
    assert!(a.std(0) < 1e-3);
}

#[test]
fn empty_nan_and_errors() {
    let e = arr(Vec::<f64>::new(), &[0, 3]);
    assert_eq!(
        (e.sum(), e.prod(), e.max(), e.argmin()),
        (0.0, 1.0, None, None)
    );
    assert_eq!((e.any(), e.all(), e.mean().is_nan()), (false, true, true));
    assert_eq!(e.sum_axis(0).unwrap().as_slice(), &[0.0; 3]);
    assert_eq!(e.max_axis(0).unwrap_err(), Error::Empty);
    assert_eq!(e.max_axis(1).unwrap().shape(), &[0]);
    assert_eq!(
        e.sum_axis(2).unwrap_err(),
        Error::AxisOutOfRange { axis: 2, ndim: 2 }
    );
    let mut data = vec![1.0; 300];
    (data[77], data[200]) = (f64::NAN, f64::NAN);
    let a = arr(data, &[300]);
    assert!(a.max().unwrap().is_nan() && a.min().unwrap().is_nan());
    assert_eq!((a.argmax(), a.argmin()), (Some(77), Some(77)));
    assert!(arr(vec![true, false], &[2]).any() && !arr(vec![true, false], &[2]).all());
    assert_eq!(arr(vec![u8::MAX; 3], &[3]).sum(), 765);
    assert_eq!(arr(vec![5], &[]).max(), Some(5));
}
