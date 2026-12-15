use numers::{
    Array, Error, cholesky, det, eigh, inv, lstsq, matmul, matrix_rank, pinv, qr, slogdet, solve,
    svd, svdvals,
};

fn close(a: &[f64], b: &[f64]) {
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter().zip(b) {
        assert!((x - y).abs() <= 1e-12 * y.abs().max(1.0), "{a:?} != {b:?}");
    }
}

#[test]
fn small_matrices() -> Result<(), Error> {
    let a = Array::from_vec(vec![4.0, 2.0, 2.0, 3.0], &[2, 2])?;
    close(
        solve(&a, &Array::from_vec(vec![2.0, 1.0], &[2])?)?.as_slice(),
        &[0.5, 0.0],
    );
    close(inv(&a)?.as_slice(), &[0.375, -0.25, -0.25, 0.5]);
    close(&[det(&a)?], &[8.0]);
    assert_eq!(
        slogdet(&Array::from_vec(vec![0.0, 1.0, 1.0, 0.0], &[2, 2])?)?,
        (-1.0, 0.0)
    );
    close(
        cholesky(&a, false)?.as_slice(),
        &[2.0, 0.0, 1.0, 2f64.sqrt()],
    );
    close(
        cholesky(&a, true)?.as_slice(),
        &[2.0, 1.0, 0.0, 2f64.sqrt()],
    );
    assert_eq!(
        inv(&Array::from_vec(vec![1.0, 2.0, 2.0, 4.0], &[2, 2])?),
        Err(Error::Singular)
    );
    assert_eq!(
        cholesky(&Array::from_vec(vec![-1.0, 0.0, 0.0, 1.0], &[2, 2])?, false),
        Err(Error::NotPositiveDefinite)
    );
    assert_eq!(
        det(&Array::from_vec(vec![1.0, 2.0], &[2])?),
        Err(Error::ShapeMismatch)
    );

    // Transposed views work as they are.
    let t = a.view().t();
    close(inv(&t)?.as_slice(), &[0.375, -0.25, -0.25, 0.5]);
    Ok(())
}

#[test]
fn decompositions_rebuild_the_matrix() -> Result<(), Error> {
    for scale in [1.0, 1e-300, 1e300] {
        let a = Array::from_vec(
            [1.0, 2.0, 3.0, 4.0, 5.0, 7.0].map(|x| x * scale).to_vec(),
            &[3, 2],
        )?;
        let (u, s, vh) = svd(&a, false)?;
        let s2 = Array::from_vec(vec![s.as_slice()[0], 0.0, 0.0, s.as_slice()[1]], &[2, 2])?;
        let rebuilt = matmul(&matmul(&u, &s2)?, &vh)?;
        close(
            &rebuilt
                .as_slice()
                .iter()
                .map(|x| x / scale)
                .collect::<Vec<_>>(),
            &[1.0, 2.0, 3.0, 4.0, 5.0, 7.0],
        );
        close(svdvals(&a)?.as_slice(), s.as_slice());
        let (q, r) = qr(&a, true)?;
        assert_eq!((q.shape(), r.shape()), (&[3, 3][..], &[3, 2][..]));
        assert_eq!(matrix_rank(&a)?, 2);
        let g = Array::from_vec(vec![2.0 * scale, scale, scale, 2.0 * scale], &[2, 2])?;
        let (w, v) = eigh(&g, false)?;
        close(
            &w.as_slice().iter().map(|x| x / scale).collect::<Vec<_>>(),
            &[1.0, 3.0],
        );
        assert_eq!(v.shape(), [2, 2]);
    }
    let a = Array::from_vec(vec![1.0, 1.0, 1.0, 2.0, 1.0, 3.0], &[3, 2])?;
    let fit = lstsq(&a, &Array::from_vec(vec![1.0, 2.0, 2.0], &[3])?, None)?;
    close(fit.x.as_slice(), &[2.0 / 3.0, 0.5]);
    close(fit.residuals.as_slice(), &[1.0 / 6.0]);
    assert_eq!(fit.rank, 2);
    close(
        matmul(&pinv(&a, 1e-15)?, &a)?.as_slice(),
        &[1.0, 0.0, 0.0, 1.0],
    );
    Ok(())
}
