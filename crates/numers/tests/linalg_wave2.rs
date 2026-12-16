use numers::{
    Array, EinsumOptimize, Error, MatrixNormOrd, cond, eig, eigvals, einsum, einsum_path, kron,
    matrix_norm, matrix_power, matrix_power_neg, matvec, multi_dot, parse_subscripts, tensordot,
    tensordot_axes, tensorinv, tensorsolve, vecdot, vecmat, vector_norm,
};

fn approx_eq(a: &[f64], b: &[f64], tol: f64) {
    assert_eq!(a.len(), b.len(), "length mismatch: {a:?} vs {b:?}");
    for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
        assert!(
            (x - y).abs() <= tol,
            "mismatch at {i}: {x} vs {y} (tol {tol})"
        );
    }
}

#[test]
fn kron_basic_and_mixed_dims() {
    let a = Array::from_vec(vec![1, 10, 100], &[3]).unwrap();
    let b = Array::from_vec(vec![1, 2], &[2]).unwrap();
    let k = kron(&a, &b).unwrap();
    assert_eq!(k.shape(), &[6]);
    assert_eq!(k.as_slice(), &[1, 2, 10, 20, 100, 200]);

    let m = Array::from_vec(vec![1, 0, 0, 2], &[2, 2]).unwrap();
    let v = Array::from_vec(vec![3, 4], &[2]).unwrap();
    let km = kron(&m, &v).unwrap();
    assert_eq!(km.shape(), &[2, 4]);
    assert_eq!(km.as_slice(), &[3, 4, 0, 0, 0, 0, 6, 8]);

    let s = Array::from_vec(vec![5], &[]).unwrap();
    let ks = kron(&s, &v).unwrap();
    assert_eq!(ks.shape(), &[2]);
    assert_eq!(ks.as_slice(), &[15, 20]);

    let ks0 = kron(&s, &s).unwrap();
    assert_eq!(ks0.shape(), &[]);
    assert_eq!(ks0.as_slice(), &[25]);
}

#[test]
fn tensordot_and_axes() {
    let a = Array::arange(0.0, 24.0, 1.0)
        .unwrap()
        .reshape(&[2, 3, 4])
        .unwrap();
    let b = Array::arange(0.0, 60.0, 1.0)
        .unwrap()
        .reshape(&[3, 4, 5])
        .unwrap();
    let td = tensordot_axes(&a, &b, 2).unwrap();
    assert_eq!(td.shape(), &[2, 5]);
    // Sum over j,k of (j*4+k) * (j*20 + k*5 + l)
    let td_explicit = tensordot(&a, &b, &[1, 2], &[0, 1]).unwrap();
    assert_eq!(td.as_slice(), td_explicit.as_slice());

    let c = Array::from_vec(vec![1, 2, 3], &[3]).unwrap();
    let d = Array::from_vec(vec![4, 5, 6], &[3]).unwrap();
    let scalar = tensordot_axes(&c, &d, 1).unwrap();
    assert_eq!(scalar.shape(), &[]);
    assert_eq!(scalar.as_slice(), &[32]);

    let outer_td = tensordot_axes(&c, &d, 0).unwrap();
    assert_eq!(outer_td.shape(), &[3, 3]);
    assert_eq!(outer_td.as_slice(), &[4, 5, 6, 8, 10, 12, 12, 15, 18]);
}

#[test]
fn vecdot_matvec_vecmat() {
    let a = Array::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).unwrap();
    let b = Array::from_vec(vec![10.0, 20.0, 30.0], &[3]).unwrap();
    let vd = vecdot(&a, &b, -1).unwrap();
    assert_eq!(vd.shape(), &[2]);
    assert_eq!(vd.as_slice(), &[140.0, 320.0]);

    let mv = matvec(&a, &b).unwrap();
    assert_eq!(mv.shape(), &[2]);
    assert_eq!(mv.as_slice(), &[140.0, 320.0]);

    let w = Array::from_vec(vec![1.0, 2.0], &[2]).unwrap();
    let vm = vecmat(&w, &a).unwrap();
    assert_eq!(vm.shape(), &[3]);
    assert_eq!(vm.as_slice(), &[9.0, 12.0, 15.0]);
}

#[test]
fn matrix_power_and_multi_dot() {
    let a = Array::from_vec(vec![1.0, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
    let p0 = matrix_power(&a, 0).unwrap();
    assert_eq!(p0.as_slice(), &[1.0, 0.0, 0.0, 1.0]);
    let p3 = matrix_power(&a, 3).unwrap();
    assert_eq!(p3.as_slice(), &[37.0, 54.0, 81.0, 118.0]);
    let p_neg = matrix_power_neg(&a, -2).unwrap();
    // inv(a)^2
    let inv_a = numers::inv(&a).unwrap();
    let expected = numers::matmul(&inv_a, &inv_a).unwrap();
    approx_eq(p_neg.as_slice(), expected.as_slice(), 1e-12);

    let m1 = Array::from_vec(vec![1.0, 2.0, 3.0], &[3]).unwrap();
    let m2 = Array::from_vec(vec![1.0, 0.0, 0.0, 2.0, 0.0, 3.0], &[3, 2]).unwrap();
    let m3 = Array::from_vec(vec![4.0, 5.0], &[2]).unwrap();
    let md = multi_dot(&[m1.view(), m2.view(), m3.view()]).unwrap();
    assert_eq!(md.shape(), &[]);
    // [1, 2, 3] @ [[1,0],[0,2],[0,3]] = [1, 13], dot [4, 5] = 69
    approx_eq(md.as_slice(), &[69.0], 1e-12);
}

#[test]
fn norms_and_cond() {
    let a = Array::from_vec(vec![1.0, -2.0, 3.0, 4.0], &[2, 2]).unwrap();
    approx_eq(
        matrix_norm(&a, MatrixNormOrd::Fro).unwrap().as_slice(),
        &[30.0_f64.sqrt()],
        1e-12,
    );
    approx_eq(
        matrix_norm(&a, MatrixNormOrd::P1).unwrap().as_slice(),
        &[6.0],
        1e-12,
    );
    approx_eq(
        matrix_norm(&a, MatrixNormOrd::Neg1).unwrap().as_slice(),
        &[4.0],
        1e-12,
    );
    approx_eq(
        matrix_norm(&a, MatrixNormOrd::Inf).unwrap().as_slice(),
        &[7.0],
        1e-12,
    );
    approx_eq(
        matrix_norm(&a, MatrixNormOrd::NegInf).unwrap().as_slice(),
        &[3.0],
        1e-12,
    );
    let nuc = matrix_norm(&a, MatrixNormOrd::Nuc).unwrap().as_slice()[0];
    let p2 = matrix_norm(&a, MatrixNormOrd::P2).unwrap().as_slice()[0];
    let n2 = matrix_norm(&a, MatrixNormOrd::Neg2).unwrap().as_slice()[0];
    assert!(nuc > p2 && p2 > n2 && n2 > 0.0);

    let v = Array::from_vec(vec![3.0, -4.0, 0.0], &[3]).unwrap();
    approx_eq(
        vector_norm(&v, &[0], 2.0).unwrap().as_slice(),
        &[5.0],
        1e-12,
    );
    approx_eq(
        vector_norm(&v, &[0], 1.0).unwrap().as_slice(),
        &[7.0],
        1e-12,
    );
    approx_eq(
        vector_norm(&v, &[0], 0.0).unwrap().as_slice(),
        &[2.0],
        1e-12,
    );
    approx_eq(
        vector_norm(&v, &[0], f64::INFINITY).unwrap().as_slice(),
        &[4.0],
        1e-12,
    );
    approx_eq(
        vector_norm(&v, &[0], f64::NEG_INFINITY).unwrap().as_slice(),
        &[0.0],
        1e-12,
    );
    assert_eq!(
        vector_norm(&v, &[0], -1.0).unwrap_err(),
        Error::InvalidValue
    );

    let c2 = cond(&a, None).unwrap().as_slice()[0];
    approx_eq(&[c2], &[p2 / n2], 1e-12);
    let c1 = cond(&a, Some(MatrixNormOrd::P1)).unwrap().as_slice()[0];
    assert!(c1 >= 1.0);
}

#[test]
fn eig_real_and_complex() {
    // Symmetric / real eigenvalues
    let r = Array::from_vec(vec![2.0, 1.0, 0.0, 3.0], &[2, 2]).unwrap();
    let res = eig(&r).unwrap();
    assert!(!res.is_complex);
    let mut vals = res.values_re.as_slice().to_vec();
    vals.sort_by(|a, b| a.total_cmp(b));
    approx_eq(&vals, &[2.0, 3.0], 1e-12);

    // Rotation matrix -> complex conjugate eigenvalues +-i
    let rot = Array::from_vec(vec![0.0, -1.0, 1.0, 0.0], &[2, 2]).unwrap();
    let cres = eig(&rot).unwrap();
    assert!(cres.is_complex);
    approx_eq(cres.values_re.as_slice(), &[0.0, 0.0], 1e-12);
    let mut ims = cres.values_im.as_slice().to_vec();
    ims.sort_by(|a, b| a.total_cmp(b));
    approx_eq(&ims, &[-1.0, 1.0], 1e-12);

    // Check A v = lambda v for each eigenpair
    let vre = cres.vectors_re.as_slice();
    let vim = cres.vectors_im.as_slice();
    let wre = cres.values_re.as_slice();
    let wim = cres.values_im.as_slice();
    for j in 0..2 {
        // Row 0 of A * v is -v[1], equals lambda * v[0]
        let lhs0_re = -vre[2 + j];
        let lhs0_im = -vim[2 + j];
        let rhs0_re = wre[j] * vre[j] - wim[j] * vim[j];
        let rhs0_im = wre[j] * vim[j] + wim[j] * vre[j];
        approx_eq(&[lhs0_re, lhs0_im], &[rhs0_re, rhs0_im], 1e-12);
    }

    let ev = eigvals(&rot).unwrap();
    assert!(ev.is_complex);
}

#[test]
fn tensorinv_and_tensorsolve() {
    let eye4 = Array::from_vec(
        vec![
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ],
        &[2, 2, 2, 2],
    )
    .unwrap();
    let inv4 = tensorinv(&eye4, 2).unwrap();
    assert_eq!(inv4.shape(), &[2, 2, 2, 2]);
    approx_eq(inv4.as_slice(), eye4.as_slice(), 1e-12);

    let b = Array::from_vec(vec![1.0, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
    let sol = tensorsolve(&eye4, &b, None).unwrap();
    assert_eq!(sol.shape(), &[2, 2]);
    approx_eq(sol.as_slice(), b.as_slice(), 1e-12);
}

#[test]
fn einsum_and_path_cases() {
    let a = Array::from_vec(vec![1.0, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
    let b = Array::from_vec(vec![5.0, 6.0, 7.0, 8.0], &[2, 2]).unwrap();
    let c = Array::from_vec(vec![1.0, 0.0, 0.0, 2.0], &[2, 2]).unwrap();

    // Matrix chain
    let spec = parse_subscripts("ij,jk,kl->il", &[a.shape(), b.shape(), c.shape()]).unwrap();
    let path = einsum_path(&spec, EinsumOptimize::Greedy);
    assert_eq!(path.steps.len(), 2);
    let res = einsum(
        &spec,
        &[a.view(), b.view(), c.view()],
        EinsumOptimize::Greedy,
    )
    .unwrap();
    assert_eq!(res.shape(), &[2, 2]);
    let ab = numers::matmul(&a, &b).unwrap();
    let abc = numers::matmul(&ab, &c).unwrap();
    approx_eq(res.as_slice(), abc.as_slice(), 1e-12);

    // Trace
    let tr_spec = parse_subscripts("ii->", &[a.shape()]).unwrap();
    let tr = einsum(&tr_spec, &[a.view()], EinsumOptimize::None).unwrap();
    assert_eq!(tr.shape(), &[]);
    approx_eq(tr.as_slice(), &[5.0], 1e-12);

    // Diagonal
    let diag_spec = parse_subscripts("ii->i", &[a.shape()]).unwrap();
    let diag = einsum(&diag_spec, &[a.view()], EinsumOptimize::None).unwrap();
    assert_eq!(diag.shape(), &[2]);
    approx_eq(diag.as_slice(), &[1.0, 4.0], 1e-12);

    // Implicit output + ellipsis
    let batch = Array::arange(0.0, 12.0, 1.0)
        .unwrap()
        .reshape(&[2, 2, 3])
        .unwrap();
    let batch2 = Array::arange(0.0, 6.0, 1.0)
        .unwrap()
        .reshape(&[1, 3, 2])
        .unwrap();
    let ell_spec = parse_subscripts("...ij,...jk", &[batch.shape(), batch2.shape()]).unwrap();
    let ell_res = einsum(
        &ell_spec,
        &[batch.view(), batch2.view()],
        EinsumOptimize::Greedy,
    )
    .unwrap();
    assert_eq!(ell_res.shape(), &[2, 2, 2]);
}

/// The paths that NumPy's own tests expect from `einsum_path`.
#[test]
fn einsum_paths_match_numpy() {
    fn path(eq: &str, size: impl Fn(char) -> usize, optimize: EinsumOptimize) -> Vec<Vec<usize>> {
        let terms = eq.split("->").next().unwrap().split(',');
        let shapes: Vec<Vec<usize>> = terms.map(|t| t.chars().map(&size).collect()).collect();
        let shapes: Vec<&[usize]> = shapes.iter().map(Vec::as_slice).collect();
        einsum_path(&parse_subscripts(eq, &shapes).unwrap(), optimize).steps
    }
    let sizes = |c: char| [2, 3, 4, 5, 4, 3, 2, 6, 5, 4][c as usize - 'a' as usize];
    let (greedy, optimal) = (EinsumOptimize::Greedy, EinsumOptimize::Optimal);
    type Path = &'static [&'static [usize]];
    let cases: [(&str, Path, Path); 6] = [
        (
            "acdf,jbje,gihb,hfac,gfac,gifabc,hfac",
            &[&[3, 6], &[3, 4], &[2, 4], &[2, 3], &[0, 2], &[0, 1]],
            &[&[3, 6], &[3, 4], &[2, 4], &[2, 3], &[0, 2], &[0, 1]],
        ),
        (
            "chd,bde,agbc,hiad,bdi,cgh,agdb",
            &[&[3, 4], &[0, 3], &[3, 4], &[1, 3], &[1, 2], &[0, 1]],
            &[&[0, 5], &[1, 4], &[3, 4], &[1, 3], &[1, 2], &[0, 1]],
        ),
        ("eb,cb,fb->cef", &[&[0, 2], &[0, 1]], &[&[0, 2], &[0, 1]]),
        (
            "dd,fb,be,cdb->cef",
            &[&[0, 3], &[0, 1], &[0, 1]],
            &[&[0, 3], &[0, 1], &[0, 1]],
        ),
        (
            "bca,cdb,dbf,afc->",
            &[&[1, 2], &[0, 2], &[0, 1]],
            &[&[1, 2], &[0, 2], &[0, 1]],
        ),
        (
            "dcc,fce,ea,dbf->ab",
            &[&[1, 2], &[0, 1], &[0, 1]],
            &[&[1, 2], &[0, 2], &[0, 1]],
        ),
    ];
    for (eq, by_greedy, by_optimal) in cases {
        assert_eq!(path(eq, sizes, greedy), by_greedy, "{eq} greedy");
        assert_eq!(path(eq, sizes, optimal), by_optimal, "{eq} optimal");
    }
    // Nothing fits in memory after the first pair: the rest goes in one step.
    let rest: &[&[usize]] = &[&[0, 1], &[0, 1, 2, 3, 4, 5]];
    for optimize in [greedy, optimal] {
        assert_eq!(path("a,ac,ab,ad,cd,bd,bc->", |_| 20, optimize), rest);
    }
    assert_eq!(
        path("dcc,fce,ea,dbf->ab", sizes, EinsumOptimize::None),
        [[0, 1, 2, 3]]
    );
}

/// A step of several operands, as a path can end, gives the same sum as pairs.
#[test]
fn einsum_runs_steps_of_any_length() {
    let a = Array::arange(1.0, 5.0, 1.0).unwrap();
    let spec = parse_subscripts("a,a,a,a->", &[a.shape(); 4]).unwrap();
    let views = [a.view(); 4];
    for optimize in [EinsumOptimize::None, EinsumOptimize::Greedy] {
        let res = einsum(&spec, &views, optimize).unwrap();
        approx_eq(res.as_slice(), &[1.0 + 16.0 + 81.0 + 256.0], 1e-12);
    }
}
