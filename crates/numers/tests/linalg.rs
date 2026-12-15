use numers::*;

fn naive(a: &View<f64>, b: &View<f64>) -> Vec<f64> {
    let (m, k, n) = (a.shape()[0], a.shape()[1], b.shape()[1]);
    let at = |i, j| {
        (0..k)
            .map(|l| a.get(&[i, l]).unwrap() * b.get(&[l, j]).unwrap())
            .sum()
    };
    (0..m * n).map(|x| at(x / n, x % n)).collect()
}

/// Small integers, so that every order of adding gives the same sum.
fn range(shape: &[usize]) -> Array<f64> {
    let n = shape.iter().product::<usize>() as f64;
    let a = Array::arange(0.0, n, 1.0).unwrap().map(|x| x % 11.0 - 5.0);
    a.reshape(shape).unwrap()
}

#[test]
fn every_layout_matches_a_naive_loop() -> Result<()> {
    let sizes: &[usize] = if cfg!(miri) {
        &[1, 3, 7]
    } else {
        &[1, 2, 5, 8, 17, 33]
    };
    for &m in sizes {
        for &k in sizes {
            for &n in sizes {
                // Plain, transposed, every second row backwards.
                let (a0, a1, a2) = (range(&[m, k]), range(&[k, m]), range(&[2 * m, k]));
                let (b0, b1, b2) = (range(&[k, n]), range(&[n, k]), range(&[2 * k, n]));
                let back = s![(.., -2)];
                for a in [a0.view(), a1.view().t(), a2.slice(back)?] {
                    for b in [b0.view(), b1.view().t(), b2.slice(back)?] {
                        let got = matmul(&a, &b)?;
                        assert_eq!(got.shape(), &[m, n]);
                        assert_eq!(got.as_slice(), naive(&a, &b), "{m} {k} {n}");
                        let ints = matmul(&a.cast::<i32>(), &b.cast::<i32>())?;
                        assert_eq!(ints.cast::<f64>(), got);
                        assert_eq!(
                            matmul(&a.cast::<f32>(), &b.cast::<f32>())?.cast::<f64>(),
                            got
                        );
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn vectors_stacks_and_errors() -> Result<()> {
    let (a, v) = (range(&[2, 3]), range(&[3]));
    assert_eq!(matmul(&a, &v)?.shape(), &[2]);
    assert_eq!(matmul(&v, &a.view().t())?, matmul(&a, &v)?);
    assert_eq!(matmul(&v, &v)?.shape(), &[] as &[usize]);
    assert_eq!(matmul(&v, &v)?.as_slice(), &[vdot(&v, &v)?]);
    assert_eq!(v.norm(), vdot(&v, &v)?.sqrt());
    let (x, y) = (range(&[4, 1, 2, 3]), range(&[5, 3, 2]));
    let z = matmul(&x, &y)?;
    assert_eq!(z.shape(), &[4, 5, 2, 2]);
    let part = matmul(&x.slice(s![2, 0])?, &y.slice(s![3])?)?;
    assert_eq!(z.slice(s![2, 3])?.to_array(), part);
    let empty = matmul(&range(&[2, 0]), &range(&[0, 3]))?;
    assert_eq!((empty.shape(), empty.sum()), (&[2, 3][..], 0.0));
    assert!(matmul(&a, &a).is_err());
    assert!(matmul(&a, &Array::full(&[], 1.0)?).is_err());
    assert!(vdot(&a, &v).is_err());
    let b = Array::from_vec(vec![true, false, true], &[3])?;
    assert_eq!(matmul(&b, &b)?.as_slice(), &[true]);
    assert_eq!(
        matmul(&Array::full(&[3], 100_u8)?, &Array::full(&[3], 1)?)?.as_slice(),
        &[44]
    );
    Ok(())
}

#[test]
fn cross_products() -> Result<()> {
    let (a, b) = (range(&[4, 3]), Array::from_vec(vec![2.0, -1.0, 3.0], &[3])?);
    let c = cross(&a, &b)?;
    assert_eq!(c.shape(), &[4, 3]);
    for i in 0..4 {
        let (a, c) = (a.slice(s![i])?, c.slice(s![i])?);
        assert_eq!((vdot(&a, &c)?, vdot(&b, &c)?), (0.0, 0.0));
    }
    assert_eq!(c.slice(s![0])?.to_array().as_slice(), &[-15.0, 9.0, 13.0]);
    assert!(cross(&a, &range(&[2])).is_err());
    Ok(())
}
