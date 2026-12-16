//! Continuous and multivariate probability distributions for [`Generator`].

use std::f64::consts::PI;

use faer::Side;

use crate::kernels::random::Generator;
use crate::kernels::typed::{Array, AsView};
use crate::{Error, Result};

/// Strategy for decomposing covariance matrix in [`Generator::multivariate_normal`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MvNormMethod {
    Svd,
    Eigh,
    Cholesky,
}

impl Generator {
    /// Standard normal `N(0, 1)` sample (Box-Muller polar transform with caching).
    pub fn standard_normal(&mut self) -> f64 {
        if let Some(z) = self.cached_norm.take() {
            return z;
        }
        loop {
            let x = 2.0 * self.rng.next_f64() - 1.0;
            let y = 2.0 * self.rng.next_f64() - 1.0;
            let s = x * x + y * y;
            if s > 0.0 && s < 1.0 {
                let scale = (-2.0 * s.ln() / s).sqrt();
                self.cached_norm = Some(y * scale);
                return x * scale;
            }
        }
    }

    pub fn normal(&mut self, loc: f64, scale: f64) -> Result<f64> {
        if !loc.is_finite() || !scale.is_finite() || scale < 0.0 {
            return Err(Error::InvalidValue);
        }
        Ok(loc + scale * self.standard_normal())
    }

    pub fn standard_exponential(&mut self) -> f64 {
        let u = 1.0 - self.rng.next_f64();
        -u.ln()
    }

    pub fn exponential(&mut self, scale: f64) -> Result<f64> {
        if !scale.is_finite() || scale < 0.0 {
            return Err(Error::InvalidValue);
        }
        Ok(scale * self.standard_exponential())
    }

    /// Standard Gamma(`shape`, `scale=1`): Marsaglia & Tsang (2000) for `shape >= 1` and
    /// power boost `Gamma(shape + 1) * U^(1 / shape)` for `0 < shape < 1`.
    pub fn standard_gamma(&mut self, shape: f64) -> Result<f64> {
        if !shape.is_finite() || shape < 0.0 {
            return Err(Error::InvalidValue);
        }
        if shape == 0.0 {
            return Ok(0.0);
        }
        if shape < 1.0 {
            let mut u = self.rng.next_f64();
            while u == 0.0 {
                u = self.rng.next_f64();
            }
            return Ok(self.standard_gamma(shape + 1.0)? * u.powf(1.0 / shape));
        }
        let d = shape - 1.0 / 3.0;
        let c = 1.0 / (9.0 * d).sqrt();
        loop {
            let z = self.standard_normal();
            let v_base = 1.0 + c * z;
            if v_base <= 0.0 {
                continue;
            }
            let v = v_base * v_base * v_base;
            let u = self.rng.next_f64();
            if u < 1.0 - 0.0331 * (z * z) * (z * z) {
                return Ok(d * v);
            }
            if u.ln() < 0.5 * z * z + d * (1.0 - v + v.ln()) {
                return Ok(d * v);
            }
        }
    }

    pub fn gamma(&mut self, shape: f64, scale: f64) -> Result<f64> {
        if !scale.is_finite() || scale < 0.0 {
            return Err(Error::InvalidValue);
        }
        Ok(scale * self.standard_gamma(shape)?)
    }

    pub fn beta(&mut self, a: f64, b: f64) -> Result<f64> {
        if !a.is_finite() || !b.is_finite() || a <= 0.0 || b <= 0.0 {
            return Err(Error::InvalidValue);
        }
        if a <= 1.0 && b <= 1.0 {
            // Johnk's algorithm avoids zero/zero division when `a, b < 1`.
            loop {
                let u = self.rng.next_f64();
                let v = self.rng.next_f64();
                let x = u.powf(1.0 / a);
                let y = v.powf(1.0 / b);
                let sum = x + y;
                if sum > 0.0 && sum <= 1.0 {
                    return Ok(x / sum);
                }
                if x + y == 0.0 {
                    let logx = u.ln() / a;
                    let logy = v.ln() / b;
                    let logm = logx.max(logy);
                    let lx = logx - logm;
                    let ly = logy - logm;
                    return Ok((lx - (lx.exp() + ly.exp()).ln()).exp());
                }
            }
        }
        let ga = self.standard_gamma(a)?;
        let gb = self.standard_gamma(b)?;
        let s = ga + gb;
        if s == 0.0 { Ok(0.0) } else { Ok(ga / s) }
    }

    pub fn chisquare(&mut self, df: f64) -> Result<f64> {
        if !df.is_finite() || df <= 0.0 {
            return Err(Error::InvalidValue);
        }
        Ok(2.0 * self.standard_gamma(0.5 * df)?)
    }

    pub fn dirichlet(&mut self, alpha: &[f64]) -> Result<Vec<f64>> {
        if alpha.is_empty() {
            return Err(Error::InvalidValue);
        }
        for &a in alpha {
            if !a.is_finite() || a <= 0.0 {
                return Err(Error::InvalidValue);
            }
        }
        let mut draws = Vec::with_capacity(alpha.len());
        let mut sum = 0.0;
        for &a in alpha {
            let g = self.standard_gamma(a)?;
            sum += g;
            draws.push(g);
        }
        if sum == 0.0 {
            // Degenerate tiny alphas underflow simultaneously: normalize in log space fallback.
            let mut max_idx = 0usize;
            for i in 1..alpha.len() {
                if self.rng.next_f64() < 0.5 {
                    max_idx = i;
                }
            }
            draws.fill(0.0);
            draws[max_idx] = 1.0;
        } else {
            for x in &mut draws {
                *x /= sum;
            }
        }
        Ok(draws)
    }

    pub fn f(&mut self, dfnum: f64, dfden: f64) -> Result<f64> {
        if !dfnum.is_finite() || !dfden.is_finite() || dfnum <= 0.0 || dfden <= 0.0 {
            return Err(Error::InvalidValue);
        }
        let num = self.chisquare(dfnum)? * dfden;
        let den = self.chisquare(dfden)? * dfnum;
        Ok(num / den)
    }

    pub fn gumbel(&mut self, loc: f64, scale: f64) -> Result<f64> {
        if !loc.is_finite() || !scale.is_finite() || scale < 0.0 {
            return Err(Error::InvalidValue);
        }
        let mut u = 1.0 - self.rng.next_f64();
        while u == 0.0 {
            u = 1.0 - self.rng.next_f64();
        }
        Ok(loc - scale * (-u.ln()).ln())
    }

    pub fn laplace(&mut self, loc: f64, scale: f64) -> Result<f64> {
        if !loc.is_finite() || !scale.is_finite() || scale < 0.0 {
            return Err(Error::InvalidValue);
        }
        loop {
            let u = self.rng.next_f64();
            if u > 0.0 {
                if u >= 0.5 {
                    return Ok(loc - scale * (2.0 * (1.0 - u)).ln());
                } else {
                    return Ok(loc + scale * (2.0 * u).ln());
                }
            }
        }
    }

    pub fn logistic(&mut self, loc: f64, scale: f64) -> Result<f64> {
        if !loc.is_finite() || !scale.is_finite() || scale < 0.0 {
            return Err(Error::InvalidValue);
        }
        loop {
            let u = self.rng.next_f64();
            if u > 0.0 && u < 1.0 {
                return Ok(loc + scale * (u / (1.0 - u)).ln());
            }
        }
    }

    pub fn lognormal(&mut self, mean: f64, sigma: f64) -> Result<f64> {
        if !mean.is_finite() || !sigma.is_finite() || sigma < 0.0 {
            return Err(Error::InvalidValue);
        }
        Ok((mean + sigma * self.standard_normal()).exp())
    }

    /// Multivariate normal samples of shape `[n_samples, d]` from `mean` (`d`) and `cov` (`d x d`).
    pub(crate) fn multivariate_normal(
        &mut self,
        mean: &[f64],
        cov: &Array<f64>,
        n_samples: usize,
        tol: f64,
        method: MvNormMethod,
        check_psd: bool,
    ) -> Result<Array<f64>> {
        let d = mean.len();
        if cov.as_view().shape() != [d, d] {
            return Err(Error::ShapeMismatch);
        }
        if d == 0 {
            return Array::from_vec(Vec::new(), &[n_samples, 0]);
        }
        if mean.iter().any(|x| !x.is_finite()) || cov.as_slice().iter().any(|x| !x.is_finite()) {
            return Err(Error::InvalidValue);
        }
        let mat = crate::kernels::decompose::load(cov.as_view())?;
        // Factor `cov = L * L^T` where rows/cols map standard normal vector `z` -> `x = mean + z @ L^T` (or `T @ z`).
        // Store row-major transform `transform` of size `d x d` so sample row `y = mean + z * transform^T`.
        let mut transform = vec![0.0f64; d * d];
        match method {
            MvNormMethod::Cholesky => {
                let chol = mat
                    .as_ref()
                    .llt(Side::Lower)
                    .map_err(|_| Error::InvalidValue)?;
                let l = chol.L();
                for i in 0..d {
                    for j in 0..=i {
                        transform[i * d + j] = *l.get(i, j);
                    }
                }
            }
            MvNormMethod::Eigh => {
                let eig = mat
                    .as_ref()
                    .self_adjoint_eigen(Side::Lower)
                    .map_err(|_| Error::NoConvergence)?;
                let s = eig.S().column_vector();
                let u = eig.U();
                for i in 0..d {
                    let lam = s[i];
                    if check_psd && lam < -tol {
                        return Err(Error::InvalidValue);
                    }
                    let rt = lam.max(0.0).sqrt();
                    for r in 0..d {
                        transform[r * d + i] = *u.get(r, i) * rt;
                    }
                }
            }
            MvNormMethod::Svd => {
                let svd = mat.as_ref().svd().map_err(|_| Error::NoConvergence)?;
                let s = svd.S().column_vector();
                let u = svd.U();
                let v = svd.V();
                if check_psd {
                    // Check `cov` asymmetry or negative eigenvalues via `cov - cov^T` & `U * S * V^T` vs symmetric.
                    for i in 0..d {
                        for j in 0..i {
                            if (*mat.get(i, j) - *mat.get(j, i)).abs() > tol.max(1e-12) {
                                return Err(Error::InvalidValue);
                            }
                        }
                    }
                    for i in 0..d {
                        // Singular values of symmetric PSD matrix match `|eig|` and `u[:, i] · v[:, i] >= 0` when `s[i] > tol`.
                        if s[i] > tol {
                            let dot: f64 = (0..d).map(|r| *u.get(r, i) * *v.get(r, i)).sum();
                            if dot < 0.0 {
                                return Err(Error::InvalidValue);
                            }
                        }
                    }
                }
                for i in 0..d {
                    let rt = s[i].max(0.0).sqrt();
                    for r in 0..d {
                        transform[r * d + i] = *u.get(r, i) * rt;
                    }
                }
            }
        }
        let mut out = vec![0.0f64; n_samples * d];
        let mut z = vec![0.0f64; d];
        for s in 0..n_samples {
            for zi in &mut z {
                *zi = self.standard_normal();
            }
            let row = &mut out[s * d..(s + 1) * d];
            for i in 0..d {
                let mut acc = mean[i];
                for j in 0..d {
                    acc += transform[i * d + j] * z[j];
                }
                row[i] = acc;
            }
        }
        Array::from_vec(out, &[n_samples, d])
    }

    pub fn noncentral_chisquare(&mut self, df: f64, nonc: f64) -> Result<f64> {
        if !df.is_finite() || !nonc.is_finite() || df <= 0.0 || nonc < 0.0 {
            return Err(Error::InvalidValue);
        }
        if nonc == 0.0 {
            return self.chisquare(df);
        }
        if df > 1.0 {
            let chi = self.chisquare(df - 1.0)?;
            let n = self.standard_normal() + nonc.sqrt();
            return Ok(chi + n * n);
        }
        let i = self.poisson(0.5 * nonc)?;
        self.chisquare(df + 2.0 * (i as f64))
    }

    pub fn noncentral_f(&mut self, dfnum: f64, dfden: f64, nonc: f64) -> Result<f64> {
        if !dfnum.is_finite()
            || !dfden.is_finite()
            || !nonc.is_finite()
            || dfnum <= 0.0
            || dfden <= 0.0
            || nonc < 0.0
        {
            return Err(Error::InvalidValue);
        }
        let t = self.noncentral_chisquare(dfnum, nonc)? * dfden;
        let den = self.chisquare(dfden)? * dfnum;
        Ok(t / den)
    }

    pub fn pareto(&mut self, a: f64) -> Result<f64> {
        if !a.is_finite() || a <= 0.0 {
            return Err(Error::InvalidValue);
        }
        Ok((self.standard_exponential() / a).exp_m1())
    }

    pub fn power(&mut self, a: f64) -> Result<f64> {
        if !a.is_finite() || a <= 0.0 {
            return Err(Error::InvalidValue);
        }
        let x = -(-self.standard_exponential()).exp_m1();
        Ok(x.powf(1.0 / a))
    }

    pub fn rayleigh(&mut self, scale: f64) -> Result<f64> {
        if !scale.is_finite() || scale < 0.0 {
            return Err(Error::InvalidValue);
        }
        Ok(scale * (2.0 * self.standard_exponential()).sqrt())
    }

    pub fn standard_cauchy(&mut self) -> f64 {
        let a = self.standard_normal();
        let b = loop {
            let v = self.standard_normal();
            if v != 0.0 {
                break v;
            }
        };
        a / b
    }

    pub fn standard_t(&mut self, df: f64) -> Result<f64> {
        if !df.is_finite() || df <= 0.0 {
            return Err(Error::InvalidValue);
        }
        let n = self.standard_normal();
        let g = self.standard_gamma(0.5 * df)?;
        Ok(n / (2.0 * g / df).sqrt())
    }

    pub fn triangular(&mut self, left: f64, mode: f64, right: f64) -> Result<f64> {
        if !left.is_finite()
            || !mode.is_finite()
            || !right.is_finite()
            || left > mode
            || mode > right
            || left == right
        {
            return Err(Error::InvalidValue);
        }
        let u = self.rng.next_f64();
        let base = right - left;
        let leftbase = mode - left;
        let ratio = leftbase / base;
        if u <= ratio {
            Ok(left + (u * leftbase * base).sqrt())
        } else {
            let rightbase = right - mode;
            Ok(right - ((1.0 - u) * rightbase * base).sqrt())
        }
    }

    pub fn uniform(&mut self, low: f64, high: f64) -> Result<f64> {
        if !low.is_finite() || !high.is_finite() {
            return Err(Error::InvalidValue);
        }
        Ok(low + (high - low) * self.rng.next_f64())
    }

    /// Best & Fisher (1979) algorithm for Von Mises distribution (`mu`, `kappa`).
    pub fn vonmises(&mut self, mu: f64, kappa: f64) -> Result<f64> {
        if !mu.is_finite() || !kappa.is_finite() || kappa < 0.0 {
            return Err(Error::InvalidValue);
        }
        if kappa < 1e-8 {
            return Ok(PI * (2.0 * self.rng.next_f64() - 1.0));
        }
        let s = if kappa < 1e-5 {
            1.0 / kappa + kappa
        } else {
            let r = 1.0 + (1.0 + 4.0 * kappa * kappa).sqrt();
            let rho = (r - (2.0 * r).sqrt()) / (2.0 * kappa);
            (1.0 + rho * rho) / (2.0 * rho)
        };
        let f = loop {
            let u = self.rng.next_f64();
            let z = (PI * u).cos();
            let f = (1.0 + s * z) / (s + z);
            let c = kappa * (s - f);
            let v = self.rng.next_f64();
            if v <= c * (2.0 - c) || v <= c * (1.0 - c).exp() {
                break f;
            }
        };
        let u3 = self.rng.next_f64();
        let mut ang = if u3 > 0.5 {
            mu + f.clamp(-1.0, 1.0).acos()
        } else {
            mu - f.clamp(-1.0, 1.0).acos()
        };
        ang = (ang + PI).rem_euclid(2.0 * PI) - PI;
        Ok(ang)
    }

    /// Inverse Gaussian (Wald) via Michael, Schucany & Haas (1976).
    pub fn wald(&mut self, mean: f64, scale: f64) -> Result<f64> {
        if !mean.is_finite() || !scale.is_finite() || mean <= 0.0 || scale <= 0.0 {
            return Err(Error::InvalidValue);
        }
        let mu_2l = mean / (2.0 * scale);
        let z = self.standard_normal();
        let y = mean * z * z;
        let x = mean + mu_2l * (y - (4.0 * scale * y + y * y).sqrt());
        let u = self.rng.next_f64();
        if u <= mean / (mean + x) {
            Ok(x)
        } else {
            Ok((mean * mean) / x)
        }
    }

    pub fn weibull(&mut self, a: f64) -> Result<f64> {
        if !a.is_finite() || a < 0.0 {
            return Err(Error::InvalidValue);
        }
        if a == 0.0 {
            return Ok(0.0);
        }
        Ok(self.standard_exponential().powf(1.0 / a))
    }
}
