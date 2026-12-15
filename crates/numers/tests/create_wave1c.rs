use numers::{
    Array, Error, Indexing, bartlett, blackman, diag, diag_indices, diag_indices_from, diagflat,
    hamming, hanning, indices, indices_sparse, kaiser, meshgrid, tril, tril_indices,
    tril_indices_from, triu, triu_indices, triu_indices_from, vander,
};

#[test]
fn like_and_eye_tri() {
    let base = Array::from_vec(vec![1i32, 2, 3, 4, 5, 6], &[2, 3]).unwrap();
    assert_eq!(Array::<f64>::zeros_like(&base).unwrap().shape(), &[2, 3]);
    assert_eq!(
        Array::<f64>::zeros_like(&base).unwrap().as_slice(),
        &[0.0; 6]
    );
    assert_eq!(Array::<u8>::ones_like(&base).unwrap().as_slice(), &[1u8; 6]);
    assert_eq!(
        Array::full_like(&base, -5i16).unwrap().as_slice(),
        &[-5i16; 6]
    );

    assert_eq!(
        Array::<i32>::identity(3).unwrap().as_slice(),
        &[1, 0, 0, 0, 1, 0, 0, 0, 1]
    );
    assert_eq!(
        Array::<i32>::eye_rect(2, 4, 1).unwrap().as_slice(),
        &[0, 1, 0, 0, 0, 0, 1, 0]
    );
    assert_eq!(
        Array::<i32>::eye_rect(3, 2, -1).unwrap().as_slice(),
        &[0, 0, 1, 0, 0, 1]
    );
    assert_eq!(
        Array::<i32>::eye_rect(2, 2, 5).unwrap().as_slice(),
        &[0, 0, 0, 0]
    );
    assert_eq!(
        Array::<i32>::tri(3, 4, 1).unwrap().as_slice(),
        &[1, 1, 0, 0, 1, 1, 1, 0, 1, 1, 1, 1]
    );
    assert_eq!(
        Array::<bool>::tri(2, 2, -1).unwrap().as_slice(),
        &[false, false, true, false]
    );
}

#[test]
fn spaces() {
    let (lin, step) = Array::linspace_with(0.0_f64, 1.0, 4, false).unwrap();
    assert_eq!(lin.as_slice(), &[0.0, 0.25, 0.5, 0.75]);
    assert_eq!(step, 0.25);

    let (empty, empty_step) = Array::linspace_with(0.0_f64, 1.0, 0, true).unwrap();
    assert_eq!(empty.shape(), &[0]);
    assert!(empty_step.is_nan());

    let ls = Array::<f64>::logspace(0.0, 3.0, 4, true, 2.0).unwrap();
    assert_eq!(ls.as_slice(), &[1.0, 2.0, 4.0, 8.0]);

    let gs = Array::<f64>::geomspace(-1.0, -1000.0, 4, true).unwrap();
    for (&got, &want) in gs.as_slice().iter().zip(&[-1.0, -10.0, -100.0, -1000.0]) {
        assert!((got - want).abs() <= 1e-12 * want.abs());
    }
    assert_eq!(
        Array::<f64>::geomspace(0.0, 10.0, 3, true).unwrap_err(),
        Error::InvalidValue
    );
    assert_eq!(
        Array::<f64>::geomspace(-1.0, 10.0, 3, true).unwrap_err(),
        Error::InvalidValue
    );
}

#[test]
fn tril_triu_diag_vander() {
    let a = Array::from_vec(vec![1, 2, 3, 4, 5, 6], &[2, 3]).unwrap();
    assert_eq!(tril(&a, 0).unwrap().as_slice(), &[1, 0, 0, 4, 5, 0]);
    assert_eq!(tril(&a, 1).unwrap().as_slice(), &[1, 2, 0, 4, 5, 6]);
    assert_eq!(triu(&a, 0).unwrap().as_slice(), &[1, 2, 3, 0, 5, 6]);
    assert_eq!(triu(&a, -1).unwrap().as_slice(), &[1, 2, 3, 4, 5, 6]);

    // 1-D tril broadcasts to 2-D
    let v1 = Array::from_vec(vec![10, 20, 30], &[3]).unwrap();
    assert_eq!(
        tril(&v1, 0).unwrap().as_slice(),
        &[10, 0, 0, 10, 20, 0, 10, 20, 30]
    );

    // 3-D strided view
    let b = Array::arange(1, 9, 1).unwrap().reshape(&[2, 2, 2]).unwrap();
    let bt = b.view().t();
    assert_eq!(tril(bt, 0).unwrap().as_slice(), &[1, 0, 3, 7, 2, 0, 4, 8]);

    // diag 1D -> 2D, 2D -> 1D, diagflat
    assert_eq!(diag(&v1, -1).unwrap().shape(), &[4, 4]);
    assert_eq!(diag(&a, 1).unwrap().as_slice(), &[2, 6]);
    assert_eq!(diag(&a, -1).unwrap().as_slice(), &[4]);
    let df = diagflat(&a, 0).unwrap();
    assert_eq!(df.shape(), &[6, 6]);
    assert_eq!(diag(&df, 0).unwrap().as_slice(), &[1, 2, 3, 4, 5, 6]);

    // vander
    let x = Array::from_vec(vec![1, 2, 3], &[3]).unwrap();
    assert_eq!(
        vander(&x, None, false).unwrap().as_slice(),
        &[1, 1, 1, 4, 2, 1, 9, 3, 1]
    );
    assert_eq!(
        vander(&x, Some(2), true).unwrap().as_slice(),
        &[1, 1, 1, 2, 1, 3]
    );
    assert_eq!(vander(&a, None, false).unwrap_err(), Error::ShapeMismatch);
}

#[test]
fn meshgrid_and_indices() {
    let x = Array::from_vec(vec![1, 2], &[2]).unwrap();
    let y = Array::from_vec(vec![10, 20, 30], &[3]).unwrap();

    let xy = meshgrid(&[&x, &y], Indexing::Xy, false).unwrap();
    assert_eq!(xy[0].shape(), &[3, 2]);
    assert_eq!(xy[0].as_slice(), &[1, 2, 1, 2, 1, 2]);
    assert_eq!(xy[1].as_slice(), &[10, 10, 20, 20, 30, 30]);

    let ij = meshgrid(&[&x, &y], Indexing::Ij, false).unwrap();
    assert_eq!(ij[0].shape(), &[2, 3]);
    assert_eq!(ij[0].as_slice(), &[1, 1, 1, 2, 2, 2]);
    assert_eq!(ij[1].as_slice(), &[10, 20, 30, 10, 20, 30]);

    let sp = meshgrid(&[&x, &y], Indexing::Xy, true).unwrap();
    assert_eq!(sp[0].shape(), &[1, 2]);
    assert_eq!(sp[1].shape(), &[3, 1]);

    let g: Array<i64> = indices(&[2, 3]).unwrap();
    assert_eq!(g.shape(), &[2, 2, 3]);
    assert_eq!(g.as_slice(), &[0, 0, 0, 1, 1, 1, 0, 1, 2, 0, 1, 2]);

    let gs = indices_sparse::<i32>(&[2, 3]).unwrap();
    assert_eq!(gs[0].shape(), &[2, 1]);
    assert_eq!(gs[1].shape(), &[1, 3]);

    let m = Array::<f64>::zeros(&[2, 3]).unwrap();
    let (lr, lc) = tril_indices_from(&m, 0).unwrap();
    assert_eq!(lr.as_slice(), &[0, 1, 1]);
    assert_eq!(lc.as_slice(), &[0, 0, 1]);
    assert_eq!((lr, lc), tril_indices(2, 0, 3).unwrap());

    let (ur, uc) = triu_indices_from(&m, 1).unwrap();
    assert_eq!(ur.as_slice(), &[0, 0, 1]);
    assert_eq!(uc.as_slice(), &[1, 2, 2]);
    assert_eq!((ur, uc), triu_indices(2, 1, 3).unwrap());

    let sq = Array::<f64>::zeros(&[3, 3, 3]).unwrap();
    let d = diag_indices_from(&sq).unwrap();
    assert_eq!(d.len(), 3);
    assert_eq!(d, diag_indices(3, 3).unwrap());
    assert_eq!(diag_indices_from(&m).unwrap_err(), Error::InvalidValue);
}

#[test]
fn windows() {
    for f in [
        bartlett as fn(usize) -> numers::Result<Array<f64>>,
        blackman,
        hamming,
        hanning,
    ] {
        assert_eq!(f(0).unwrap().as_slice(), &[]);
        assert_eq!(f(1).unwrap().as_slice(), &[1.0]);
    }
    assert_eq!(bartlett(5).unwrap().as_slice(), &[0.0, 0.5, 1.0, 0.5, 0.0]);
    assert!((hanning(3).unwrap().as_slice()[0] - 0.0).abs() < 1e-15);
    assert!((hanning(3).unwrap().as_slice()[1] - 1.0).abs() < 1e-15);
    assert!((hamming(3).unwrap().as_slice()[0] - 0.08).abs() < 1e-15);
    assert!((blackman(3).unwrap().as_slice()[1] - 1.0).abs() < 1e-15);
    assert_eq!(kaiser(0, 14.0).unwrap().as_slice(), &[]);
    assert_eq!(kaiser(1, 14.0).unwrap().as_slice(), &[1.0]);
    assert_eq!(kaiser(4, 0.0).unwrap().as_slice(), &[1.0, 1.0, 1.0, 1.0]);
}
