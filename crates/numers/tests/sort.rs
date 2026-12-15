//! Sorting, searching, picking and counting, against naive versions.

use numers::*;

fn arr<T>(data: Vec<T>, shape: &[usize]) -> Array<T> {
    Array::from_vec(data, shape).unwrap()
}

/// Numbers with many repetitions.
fn numbers(n: usize) -> Vec<i64> {
    (0..n as i64).map(|x| (x * 7919 + 13) % 101 - 50).collect()
}

fn check_rows<T: Reduce + std::fmt::Debug>(data: Vec<T>) {
    let n = data.len() / 6;
    let a = arr(data, &[2, n, 3]);
    let v = a.view();
    let (sorted, order) = (a.sort_axis(1).unwrap(), a.argsort_axis(1).unwrap());
    let (median, sums) = (a.median_axis(1).unwrap(), a.cumsum_axis(1).unwrap());
    for (i, k) in (0..2).flat_map(|i| (0..3).map(move |k| (i, k))) {
        let row: Vec<T> = (0..n).map(|j| *v.get(&[i, j, k]).unwrap()).collect();
        let mut want = row.clone();
        want.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let mut at: Vec<usize> = (0..n).collect();
        at.sort_by(|&a, &b| row[a].partial_cmp(&row[b]).unwrap());
        let mut sum = T::Sum::default();
        for j in 0..n {
            assert_eq!(sorted.view().get(&[i, j, k]), Some(&want[j]));
            assert_eq!(order.view().get(&[i, j, k]), Some(&at[j]));
            sum = sum.add(row[j].cast());
            assert!(*sums.view().get(&[i, j, k]).unwrap() == sum);
        }
        let middle: f64 =
            (Cast::<f64>::cast(want[n / 2]) + Cast::<f64>::cast(want[(n - 1) / 2])) / 2.0;
        let got: f64 = (*median.view().get(&[i, k]).unwrap()).cast();
        assert_eq!(got, middle);
    }
}

#[test]
fn rows_of_every_type() {
    // 100 in a row is enough for counting instead of comparing.
    for n in [6, 12, if cfg!(miri) { 60 } else { 600 }] {
        let x = numbers(n);
        check_rows(x.clone());
        check_rows(x.iter().map(|&x| x as i8).collect());
        check_rows(x.iter().map(|&x| x as i32).collect());
        check_rows(x.iter().map(|&x| (x + 50) as u8).collect());
        check_rows(x.iter().map(|&x| (x + 50) as u16).collect());
        check_rows(x.iter().map(|&x| (x + 50) as u64).collect());
        check_rows(x.iter().map(|&x| x as f32 / 4.0).collect());
        check_rows(x.iter().map(|&x| x as f64 / 4.0).collect());
        check_rows(x.iter().map(|&x| x > 0).collect());
    }
}

#[test]
fn special_floats() {
    let (nan, inf) = (f64::NAN, f64::INFINITY);
    let a = arr(
        vec![
            nan,
            1.0,
            -inf,
            -nan,
            0.0,
            inf,
            -0.0,
            -1.0,
            f64::MIN_POSITIVE,
        ],
        &[9],
    );
    let sorted = a.sort();
    assert_eq!(
        sorted.as_slice()[..7],
        [-inf, -1.0, 0.0, 0.0, f64::MIN_POSITIVE, 1.0, inf]
    );
    assert!(sorted.as_slice()[7..].iter().all(|x| x.is_nan()));
    // Equal elements keep their order: the two zeros and the two NaN.
    assert_eq!(a.argsort().as_slice(), &[2, 7, 4, 6, 8, 1, 5, 0, 3]);
    assert_eq!(a.unique().as_slice().len(), 7);
    assert!(a.median().is_nan() && a.quantile(0.5).is_nan());
    let empty = arr(Vec::<f64>::new(), &[0]);
    assert!(empty.median().is_nan() && empty.quantile(0.0).is_nan());
    assert_eq!(empty.sort().as_slice(), &[0.0; 0]);
    assert_eq!(empty.median_axis(0).unwrap_err(), Error::Empty);
    assert_eq!(
        empty.sort_axis(1).unwrap_err(),
        Error::AxisOutOfRange { axis: 1, ndim: 1 }
    );
}

#[test]
fn search_and_unique() {
    let a = arr(numbers(300), &[300]);
    let row = a.sort();
    let v = arr((-60..60).rev().collect(), &[10, 12]);
    let (left, right) = (
        row.searchsorted(&v.view().t(), Side::Left),
        row.searchsorted(&v, Side::Right),
    );
    let count = |f: &dyn Fn(i64) -> bool| row.as_slice().iter().filter(|&&x| f(x)).count();
    for (i, &at) in left.unwrap().as_slice().iter().enumerate() {
        let x = v.as_slice()[i % 10 * 12 + i / 10];
        assert_eq!(at, count(&|y| y < x));
    }
    for (&x, &at) in v.as_slice().iter().zip(right.unwrap().as_slice()) {
        assert_eq!(at, count(&|y| y <= x));
    }
    let all = a.unique_all();
    assert_eq!(all.values, a.unique());
    let (values, counts) =
        raw::distinct_counts::<i64>(a.as_slice().iter().map(|x| x.key()).collect());
    assert_eq!(
        (values.as_slice(), counts.as_slice()),
        (all.values.as_slice(), all.counts.as_slice())
    );
    for (i, &x) in a.as_slice().iter().enumerate() {
        let at = all.inverse.as_slice()[i];
        assert_eq!(all.values.as_slice()[at], x);
        assert_eq!(all.counts.as_slice()[at], count(&|y| y == x));
        assert!(all.indices.as_slice()[at] <= i);
    }
}

#[test]
fn picks_and_counts() {
    let a = arr(numbers(60), &[3, 4, 5]);
    let t = a.view().t(); // not contiguous
    for (v, shape) in [(a.view(), [3, 4, 5]), (t, [5, 4, 3])] {
        for axis in 0..3 {
            let at = [2, 0, 0, 1];
            let b = v.take(&at, axis).unwrap();
            for i in 0..b.as_slice().len() {
                let (mut s, mut index, mut rest) = (shape, [0; 3], i);
                s[axis] = 4;
                for k in (0..3).rev() {
                    (index[k], rest) = (rest % s[k], rest / s[k]);
                }
                index[axis] = at[index[axis]];
                assert_eq!(Some(&b.as_slice()[i]), v.get(&index));
            }
        }
        let positive = v.map(|x| x > 0);
        let picked = v.select(&positive).unwrap();
        let want: Vec<i64> = v
            .to_array()
            .into_vec()
            .into_iter()
            .filter(|&x| x > 0)
            .collect();
        assert_eq!(picked.as_slice(), want);
        let at = positive.nonzero();
        for (n, x) in want.iter().enumerate() {
            let index: Vec<usize> = at.iter().map(|c| c.as_slice()[n]).collect();
            assert_eq!(v.get(&index), Some(x));
        }
        let first = arr((0..shape[0]).map(|i| i != 1).collect(), &[shape[0]]);
        let others: Vec<usize> = (0..shape[0]).filter(|&i| i != 1).collect();
        assert_eq!(v.select(&first).unwrap(), v.take(&others, 0).unwrap());
    }
    assert_eq!(
        a.take(&[3], 0).unwrap_err(),
        Error::IndexOutOfRange { index: 3, len: 3 }
    );
    assert_eq!(
        a.select(&arr(vec![true], &[1])).unwrap_err(),
        Error::ShapeMismatch
    );

    let (counts, edges) = a.histogram(7, -20.0, 20.0).unwrap();
    for (i, e) in edges.as_slice().windows(2).enumerate() {
        let inside = |x: f64| x >= e[0] && (x < e[1] || i == 6 && x == e[1]);
        let want = a.as_slice().iter().filter(|&&x| inside(x as f64)).count();
        assert_eq!(counts.as_slice()[i], want);
    }
    assert!(a.histogram(0, 0.0, 1.0).is_err() && a.histogram(3, 1.0, f64::NAN).is_err());
    assert_eq!(
        bincount(&arr(vec![2, 2], &[2]), 5).as_slice(),
        &[0, 0, 2, 0, 0]
    );
}
