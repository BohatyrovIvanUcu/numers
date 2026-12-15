use numers::*;

fn range(shape: &[usize]) -> Array<i64> {
    let n = shape.iter().product::<usize>() as i64;
    Array::arange(0, n, 1).unwrap().reshape(shape).unwrap()
}

/// Python's rules, written down once more in the slowest way.
#[test]
fn every_range_matches_a_naive_loop() {
    for n in 0..5_isize {
        let a = range(&[n as usize]);
        for start in -7..7 {
            for stop in -7..7 {
                for step in [-9, -3, -2, -1, 1, 2, 3, 9, isize::MIN, isize::MAX] {
                    let clip = |i: isize| {
                        let i = if i < 0 { i + n } else { i };
                        i.clamp(-((step < 0) as isize), n - (step < 0) as isize)
                    };
                    let (mut i, stop_at) = (clip(start) as i128, clip(stop) as i128);
                    let mut want = vec![];
                    while if step > 0 { i < stop_at } else { i > stop_at } {
                        want.push(i as i64);
                        i += step as i128;
                    }
                    let got = a.slice(s![(start..stop, step)]).unwrap().to_array();
                    assert_eq!(got.as_slice(), want, "{n}: {start}..{stop}, {step}");
                }
            }
        }
    }
}

#[test]
fn slices() -> Result<()> {
    let a = range(&[3, 4, 5]);
    let part = a.slice(s![1.., -1, (.., -2)])?;
    assert_eq!(part.shape(), &[2, 3]);
    assert_eq!(part.to_array().as_slice(), &[39, 37, 35, 59, 57, 55]);
    assert_eq!(part.slice(s![1, ..2])?.to_array().as_slice(), &[59, 57]); // of a slice
    assert_eq!(a.slice(s![])?.to_array(), a);
    assert_eq!(a.slice(s![2, 3, 4])?.to_array().as_slice(), &[59]);
    assert_eq!(a.slice(s![5.., 3, 4..])?.shape(), &[0, 1]);
    assert_eq!(part.sum(), part.to_array().sum());
    let e = a.slice(s![3]).err();
    assert_eq!(e, Some(Error::IndexOutOfRange { index: 3, len: 3 }));
    assert_eq!(a.slice(s![(.., 0)]).err(), Some(Error::ZeroStep));
    let e = a.slice(s![0, 0, 0, 0]).err();
    assert_eq!(e, Some(Error::AxisOutOfRange { axis: 3, ndim: 3 }));
    Ok(())
}

#[test]
fn other_shapes() -> Result<()> {
    let a = range(&[2, 3, 4]);
    let p = a.view().permute(&[2, 0, 1])?;
    assert_eq!((p.shape(), p.get(&[3, 1, 2])), (&[4, 2, 3][..], Some(&23)));
    assert_eq!(
        a.view().permute(&[0, 0, 1]).err(),
        Some(Error::NotAPermutation)
    );
    assert_eq!(
        a.view().permute(&[0, 1]).err(),
        Some(Error::NotAPermutation)
    );
    let row = range(&[3]);
    let b = row.view().broadcast_to(&[2, 3])?;
    assert_eq!(b.to_array().as_slice(), &[0, 1, 2, 0, 1, 2]);
    assert!(row.view().broadcast_to(&[3, 2]).is_err());
    assert!(row.view().broadcast_to(&[usize::MAX, 3]).is_err());
    assert!(row.view().broadcast_to(&[1; 9]).is_err());
    assert!(row.reshape(&[2, 2]).is_err());
    Ok(())
}

#[test]
fn joining_and_assigning() -> Result<()> {
    let a = range(&[2, 3]);
    let c = concatenate(&[a.view().t(), a.view().t()], 1)?;
    assert_eq!(c.shape(), &[3, 4]);
    assert_eq!(c.as_slice(), &[0, 3, 0, 3, 1, 4, 1, 4, 2, 5, 2, 5]);
    assert_eq!(
        concatenate::<i64>(&[&a, &range(&[2, 2])], 0).err(),
        Some(Error::ShapeMismatch)
    );
    assert_eq!(
        concatenate::<i64>(&[] as &[&Array<i64>], 0).err(),
        Some(Error::Empty)
    );
    assert_eq!(
        stack(&[&a, &a, &a], 2)?
            .slice(s![1, 2])?
            .to_array()
            .as_slice(),
        &[5; 3]
    );
    assert!(stack(&[&a], 3).is_err());

    let mut z = Array::zeros(&[3, 4])?;
    z.assign(
        s![(.., -2), 1..3],
        &Array::from_vec(vec![1, 2, 3, 4], &[2, 2])?,
    )?;
    assert_eq!(z.as_slice(), &[0, 3, 4, 0, 0, 0, 0, 0, 0, 1, 2, 0]);
    z.assign(s![1], &Array::full(&[], 9)?)?;
    assert_eq!(z.slice(s![1])?.to_array().as_slice(), &[9; 4]);
    z.assign(s![3.., 4..], &Array::full(&[], 9)?)?; // nothing to write
    assert!(z.assign(s![0], &a).is_err());
    Ok(())
}

#[test]
fn creation() -> Result<()> {
    assert_eq!(Array::<bool>::ones(&[2])?.as_slice(), &[true; 2]);
    assert_eq!(Array::<f32>::eye(3)?.sum(), 3.0);
    assert_eq!(Array::<f32>::eye(0)?.shape(), &[0, 0]);
    assert_eq!(Array::arange(0_u8, 250, 100)?.as_slice(), &[0, 100, 200]);
    assert_eq!(Array::arange(5_u8, 3, 1)?.as_slice(), &[]);
    assert_eq!(Array::arange(i64::MAX - 2, i64::MAX, 1)?.shape(), &[2]);
    // Values from NumPy.
    assert_eq!(
        Array::arange(1.0, 1.3, 0.1)?.as_slice(),
        &[1.0, 1.1, 1.2000000000000002, 1.3000000000000003]
    );
    assert!(Array::arange(0.0, f64::INFINITY, 1.0).is_err());
    assert_eq!(Array::linspace(0.0, 1.0, 1)?.as_slice(), &[0.0]);
    assert_eq!(Array::<f64>::linspace(0.0, 1.0, 0)?.shape(), &[0]);
    assert_eq!(
        Array::linspace(0.1, 0.7, 4)?.as_slice(),
        &[0.1, 0.3, 0.5, 0.7]
    );
    Ok(())
}
