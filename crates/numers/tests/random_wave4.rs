//! Unit tests verifying Wave 4 `SeedSequence`, `PCG64`, `Generator`, and distributions.

use numers::{Array, Generator, MvNormMethod, Pcg64, SeedSequence};

#[test]
fn pcg64_bit_exact_with_numpy() {
    let ss = SeedSequence::from_u64(42);
    assert_eq!(
        ss.pool,
        vec![0x631d_3606, 0x07ae_90ae, 0x6fc4_be28, 0x2ced_5c75]
    );
    assert_eq!(
        ss.generate_state_u64(4),
        vec![
            0x9f1e_2e6d_cd54_0ab7,
            0xd578_73dc_79fb_94b6,
            0x7d28_2a1b_64d4_20b7,
            0x3365_7971_4692_d5ff,
        ]
    );

    let mut pcg = Pcg64::from_seed_sequence(ss);
    assert_eq!(pcg.state, 0xcea4_4f67_9879_8f2a_acbc_7c9d_6886_0ac8);
    assert_eq!(pcg.inc, 0xfa50_5436_c9a8_416e_66ca_f2e2_8d25_abff);

    let raw4: Vec<u64> = (0..4).map(|_| pcg.next_u64()).collect();
    assert_eq!(
        raw4,
        vec![
            0xc621_fbcd_16d9_2688,
            0x705a_5661_a791_ffc1,
            0xdbcd_12c2_6eda_1624,
            0xb286_b60e_1600_888d,
        ]
    );

    let mut g = Generator::from_u64(42);
    let rand3 = g.random_f64(&[3]).unwrap();
    assert_eq!(
        rand3.as_slice(),
        &[0.7739560485559633, 0.4388784397520523, 0.8585979199113825]
    );

    let mut g_f32 = Generator::from_u64(42);
    let rf32 = g_f32.random_f32(&[3]).unwrap();
    assert_eq!(rf32.as_slice(), &[0.08925092f32, 0.773956f32, 0.6545715f32]);

    let mut g_bytes = Generator::from_u64(42);
    assert_eq!(
        g_bytes.bytes(8),
        vec![0x88, 0x26, 0xd9, 0x16, 0xcd, 0xfb, 0x21, 0xc6]
    );

    let mut g_ints = Generator::from_u64(42);
    let ints: Vec<i64> = (0..5)
        .map(|_| g_ints.integers_i64(0, 100, false).unwrap())
        .collect();
    assert_eq!(ints, vec![8, 77, 65, 43, 43]);

    let mut g_spawn = Generator::from_u64(42);
    let children = g_spawn.spawn(2);
    assert_eq!(
        children[0].rng.state,
        0x7186_bcab_0404_64f2_0fdd_8f9b_123e_6ded
    );
    assert_eq!(
        children[0].rng.inc,
        0x3921_b5f6_457c_6d36_effa_96ec_e82d_f523
    );
}

#[test]
fn discrete_and_continuous_distributions() {
    let mut g = Generator::from_u64(123);
    let n = 4000;
    let bin_mean = (0..n)
        .map(|_| g.binomial(20, 0.3).unwrap() as f64)
        .sum::<f64>()
        / n as f64;
    assert!((bin_mean - 6.0).abs() < 0.25, "bin_mean={bin_mean}");

    let pois_mean = (0..n).map(|_| g.poisson(14.0).unwrap() as f64).sum::<f64>() / n as f64;
    assert!((pois_mean - 14.0).abs() < 0.4, "pois_mean={pois_mean}");

    let norm_draws: Vec<f64> = (0..n).map(|_| g.normal(2.5, 1.5).unwrap()).collect();
    let norm_mean = norm_draws.iter().sum::<f64>() / n as f64;
    assert!((norm_mean - 2.5).abs() < 0.15, "norm_mean={norm_mean}");

    let gam_mean = (0..n).map(|_| g.gamma(3.0, 2.0).unwrap()).sum::<f64>() / n as f64;
    assert!((gam_mean - 6.0).abs() < 0.3, "gam_mean={gam_mean}");

    let beta_draws: Vec<f64> = (0..n).map(|_| g.beta(2.0, 5.0).unwrap()).collect();
    let beta_mean = beta_draws.iter().sum::<f64>() / n as f64;
    assert!(
        (beta_mean - 2.0 / 7.0).abs() < 0.03,
        "beta_mean={beta_mean}"
    );
    assert!(beta_draws.iter().all(|&x| (0.0..=1.0).contains(&x)));

    let dir = g.dirichlet(&[1.0, 2.0, 3.0]).unwrap();
    assert!((dir.iter().sum::<f64>() - 1.0).abs() < 1e-12);

    let cov = Array::from_vec(vec![1.0, 0.5, 0.5, 2.0], &[2, 2]).unwrap();
    let mv = g
        .multivariate_normal(&[1.0, -1.0], &cov, 500, 1e-8, MvNormMethod::Svd, true)
        .unwrap();
    assert_eq!(mv.as_slice().len(), 1000);
}
