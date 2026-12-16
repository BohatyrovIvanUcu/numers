//! Modern NumPy random number generator: `SeedSequence`, `PCG64`, `Generator`,
//! permutations/sampling, and discrete distributions.

use std::collections::hash_map::RandomState;
use std::hash::{BuildHasher, Hasher};

use crate::kernels::typed::Array;
use crate::{Error, Result};

const INIT_A: u32 = 0x43b0_d7e5;
const MULT_A: u32 = 0x931e_8875;
const INIT_B: u32 = 0x8b51_f9dd;
const MULT_B: u32 = 0x58f3_8ded;
const MIX_MULT_L: u32 = 0xca01_f9dd;
const MIX_MULT_R: u32 = 0x4973_f715;
const XSHIFT: u32 = 16;
const DEFAULT_POOL_SIZE: usize = 4;

const PCG_MULT: u128 = 0x2360_ED05_1FC6_5DA4_4385_DF64_9FCC_F645;

fn hashmix(value: u32, hash_const: &mut u32) -> u32 {
    let mut v = value ^ *hash_const;
    *hash_const = hash_const.wrapping_mul(MULT_A);
    v = v.wrapping_mul(*hash_const);
    v ^ (v >> XSHIFT)
}

fn mix(x: u32, y: u32) -> u32 {
    let result = MIX_MULT_L
        .wrapping_mul(x)
        .wrapping_sub(MIX_MULT_R.wrapping_mul(y));
    result ^ (result >> XSHIFT)
}

/// Reads `n_words` of OS entropy without external crates (`/dev/urandom` on Unix + hasher fallback).
pub fn os_entropy_u32(n_words: usize) -> Vec<u32> {
    let mut out = vec![0u32; n_words];
    #[cfg(unix)]
    if let Ok(mut f) = std::fs::File::open("/dev/urandom") {
        use std::io::Read;
        let bytes =
            unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), n_words * 4) };
        if f.read_exact(bytes).is_ok() {
            return out;
        }
    }
    for slot in &mut out {
        let mut h = RandomState::new().build_hasher();
        h.write_u64(*slot as u64 ^ 0x9e37_79b9_7f4a_7c15);
        *slot = h.finish() as u32;
    }
    out
}

/// Exact NumPy `SeedSequence` implementation for reproducible, spawnable entropy mixing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SeedSequence {
    pub entropy: Vec<u32>,
    pub spawn_key: Vec<u32>,
    pub pool_size: usize,
    pub n_children_spawned: u32,
    pub pool: Vec<u32>,
}

impl SeedSequence {
    /// Builds a `SeedSequence` from explicit `u32` entropy words, `spawn_key`, and `pool_size`.
    /// Passing empty `entropy` reads 4 fresh `u32` OS entropy words (`128` bits), matching NumPy.
    pub fn from_words(entropy: Option<Vec<u32>>, spawn_key: Vec<u32>, pool_size: usize) -> Self {
        let pool_size = pool_size.max(1);
        let entropy = entropy.unwrap_or_else(|| os_entropy_u32(4));
        let mut assembled = entropy.clone();
        if !spawn_key.is_empty() {
            if assembled.len() < pool_size {
                assembled.resize(pool_size, 0);
            }
            assembled.extend_from_slice(&spawn_key);
        }
        let pool = Self::mix_entropy(pool_size, &assembled);
        Self {
            entropy,
            spawn_key,
            pool_size,
            n_children_spawned: 0,
            pool,
        }
    }

    /// Convenience constructor for a single `u64` seed matching `numpy.random.SeedSequence(seed)`.
    pub fn from_u64(seed: u64) -> Self {
        let lo = seed as u32;
        let hi = (seed >> 32) as u32;
        let words = if hi == 0 { vec![lo] } else { vec![lo, hi] };
        Self::from_words(Some(words), Vec::new(), DEFAULT_POOL_SIZE)
    }

    /// Convenience constructor for a single `u128` seed.
    pub fn from_u128(mut seed: u128) -> Self {
        if seed == 0 {
            return Self::from_words(Some(vec![0]), Vec::new(), DEFAULT_POOL_SIZE);
        }
        let mut words = Vec::new();
        while seed > 0 {
            words.push(seed as u32);
            seed >>= 32;
        }
        Self::from_words(Some(words), Vec::new(), DEFAULT_POOL_SIZE)
    }

    /// Matches `SeedSequence.mix_entropy` in NumPy.
    fn mix_entropy(pool_size: usize, entropy_array: &[u32]) -> Vec<u32> {
        let mut mixer = vec![0u32; pool_size];
        let mut hash_const = INIT_A;

        for (i, slot) in mixer.iter_mut().enumerate().take(pool_size) {
            let val = entropy_array.get(i).copied().unwrap_or(0);
            *slot = hashmix(val, &mut hash_const);
        }
        for i_src in 0..pool_size {
            for i_dst in 0..pool_size {
                if i_src != i_dst {
                    let h = hashmix(mixer[i_src], &mut hash_const);
                    mixer[i_dst] = mix(mixer[i_dst], h);
                }
            }
        }
        for &val in entropy_array.iter().skip(pool_size) {
            for dst in &mut mixer {
                let h = hashmix(val, &mut hash_const);
                *dst = mix(*dst, h);
            }
        }
        mixer
    }

    /// Generates `n` `u32` words matching `SeedSequence.generate_state(n, dtype=uint32)`.
    pub fn generate_state_u32(&self, n: usize) -> Vec<u32> {
        let mut state = Vec::with_capacity(n);
        let mut hash_const = INIT_B;
        for i in 0..n {
            let mut data_val = self.pool[i % self.pool.len()];
            data_val ^= hash_const;
            hash_const = hash_const.wrapping_mul(MULT_B);
            data_val = data_val.wrapping_mul(hash_const);
            data_val ^= data_val >> XSHIFT;
            state.push(data_val);
        }
        state
    }

    /// Generates `n` `u64` words matching `SeedSequence.generate_state(n, dtype=uint64)`.
    pub fn generate_state_u64(&self, n: usize) -> Vec<u64> {
        let words = self.generate_state_u32(n * 2);
        words
            .as_chunks::<2>()
            .0
            .iter()
            .map(|w| (w[0] as u64) | ((w[1] as u64) << 32))
            .collect()
    }

    /// Spawns `n_children` independent child `SeedSequence` objects.
    pub fn spawn(&mut self, n_children: usize) -> Vec<SeedSequence> {
        let mut children = Vec::with_capacity(n_children);
        for i in self.n_children_spawned..self.n_children_spawned.saturating_add(n_children as u32)
        {
            let mut child_key = self.spawn_key.clone();
            child_key.push(i);
            children.push(Self::from_words(
                Some(self.entropy.clone()),
                child_key,
                self.pool_size,
            ));
        }
        self.n_children_spawned = self.n_children_spawned.saturating_add(n_children as u32);
        children
    }
}

/// Exact NumPy `PCG64` (`PCG-XSL-RR-128/64`) bit generator.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Pcg64 {
    pub state: u128,
    pub inc: u128,
    pub has_uint32: bool,
    pub uinteger: u32,
    pub seed_seq: SeedSequence,
}

impl Pcg64 {
    /// Seeds `PCG64` from a [`SeedSequence`] identically to `numpy.random.PCG64(seed_seq)`.
    pub fn from_seed_sequence(seed_seq: SeedSequence) -> Self {
        let s = seed_seq.generate_state_u64(4);
        let initstate = ((s[0] as u128) << 64) | (s[1] as u128);
        let initseq = ((s[2] as u128) << 64) | (s[3] as u128);
        let inc = (initseq << 1) | 1;
        let mut state = 0u128;
        state = state.wrapping_mul(PCG_MULT).wrapping_add(inc);
        state = state.wrapping_add(initstate);
        state = state.wrapping_mul(PCG_MULT).wrapping_add(inc);
        Self {
            state,
            inc,
            has_uint32: false,
            uinteger: 0,
            seed_seq,
        }
    }

    pub fn from_u64(seed: u64) -> Self {
        Self::from_seed_sequence(SeedSequence::from_u64(seed))
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_mul(PCG_MULT).wrapping_add(self.inc);
        let xorshifted = ((self.state >> 64) as u64) ^ (self.state as u64);
        let rot = (self.state >> 122) as u32;
        xorshifted.rotate_right(rot)
    }

    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        if self.has_uint32 {
            self.has_uint32 = false;
            self.uinteger
        } else {
            let v = self.next_u64();
            self.has_uint32 = true;
            self.uinteger = (v >> 32) as u32;
            v as u32
        }
    }

    /// Standard `[0.0, 1.0)` `f64` draw matching `numpy.random.PCG64` (`(next_u64() >> 11) * 2^-53`).
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64))
    }

    /// Standard `[0.0, 1.0)` `f32` draw matching NumPy (`(next_u32() >> 8) * 2^-24`).
    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        (self.next_u32() >> 8) as f32 * (1.0 / ((1u32 << 24) as f32))
    }

    /// Advances the internal 128-bit LCG state by `delta` steps in `O(log delta)` time.
    pub fn advance(&mut self, mut delta: u128) {
        let mut cur_mult = PCG_MULT;
        let mut cur_plus = self.inc;
        let mut acc_mult = 1u128;
        let mut acc_plus = 0u128;
        while delta > 0 {
            if delta & 1 != 0 {
                acc_mult = acc_mult.wrapping_mul(cur_mult);
                acc_plus = acc_plus.wrapping_mul(cur_mult).wrapping_add(cur_plus);
            }
            cur_plus = cur_mult.wrapping_add(1).wrapping_mul(cur_plus);
            cur_mult = cur_mult.wrapping_mul(cur_mult);
            delta >>= 1;
        }
        self.state = acc_mult.wrapping_mul(self.state).wrapping_add(acc_plus);
        self.has_uint32 = false;
        self.uinteger = 0;
    }

    /// Fills `dst` with little-endian bytes from successive `next_u64()` calls (matching `rng.bytes`).
    pub fn fill_bytes(&mut self, dst: &mut [u8]) {
        let (chunks, rem) = dst.as_chunks_mut::<8>();
        for chunk in chunks {
            *chunk = self.next_u64().to_le_bytes();
        }
        if !rem.is_empty() {
            let tail = self.next_u64().to_le_bytes();
            rem.copy_from_slice(&tail[..rem.len()]);
        }
    }

    /// Lemire's rejection-free bounded 32-bit sampler (`0..=rng`, matching NumPy's `bounded_uint32`).
    #[inline]
    pub fn bounded_u32(&mut self, rng: u32) -> u32 {
        if rng == u32::MAX {
            return self.next_u32();
        }
        let r = (rng as u64) + 1;
        let mut m = (self.next_u32() as u64) * r;
        let mut leftover = m as u32 as u64;
        if leftover < r {
            let threshold = (u32::MAX as u64 + 1 - r) % r;
            while leftover < threshold {
                m = (self.next_u32() as u64) * r;
                leftover = m as u32 as u64;
            }
        }
        (m >> 32) as u32
    }

    /// Lemire's bounded 64-bit sampler (`0..=rng`, matching NumPy's `bounded_uint64`).
    #[inline]
    pub fn bounded_u64(&mut self, rng: u64) -> u64 {
        if rng <= u32::MAX as u64 {
            return self.bounded_u32(rng as u32) as u64;
        }
        if rng == u64::MAX {
            return self.next_u64();
        }
        let r = (rng as u128) + 1;
        let mut m = (self.next_u64() as u128) * r;
        let mut leftover = m as u64 as u128;
        if leftover < r {
            let threshold = ((1u128 << 64) - r) % r;
            while leftover < threshold {
                m = (self.next_u64() as u128) * r;
                leftover = m as u64 as u128;
            }
        }
        (m >> 64) as u64
    }

    /// Masked rejection sampler matching NumPy's `bounded_uint8` / `bounded_uint16`.
    /// The next `bits` bits of `buf`, from a new 32-bit draw when it has none left: how NumPy
    /// gives bools and integers of 8 and 16 bits several to a draw.
    fn buffered(&mut self, buf: &mut BitBuffer, bits: u32) -> u32 {
        if buf.left == 0 {
            buf.bits = self.next_u32();
            buf.left = 32 / bits - 1;
        } else {
            buf.bits >>= bits;
            buf.left -= 1;
        }
        buf.bits
    }

    /// A bool, as NumPy's `buffered_bounded_bool` for a range of two values.
    pub fn buffered_bool(&mut self, buf: &mut BitBuffer) -> bool {
        self.buffered(buf, 1) & 1 != 0
    }

    /// `0..=rng` from integers of `bits` (8 or 16) bits, as NumPy's
    /// `buffered_bounded_lemire_uint8`/`uint16`: Lemire's method on buffered draws.
    pub fn buffered_bounded(&mut self, rng: u32, bits: u32, buf: &mut BitBuffer) -> u32 {
        let max = (1u32 << bits) - 1;
        if rng == 0 {
            return 0;
        }
        if rng >= max {
            return self.buffered(buf, bits) & max;
        }
        let r = rng + 1;
        let mut m = (self.buffered(buf, bits) & max) * r;
        let mut leftover = m & max;
        if leftover < r {
            let threshold = (max - rng) % r;
            while leftover < threshold {
                m = (self.buffered(buf, bits) & max) * r;
                leftover = m & max;
            }
        }
        m >> bits
    }
}

/// Bits left over from a 32-bit draw, for [`Pcg64::buffered_bounded`]. A new one for each call of
/// `Generator.integers`, as NumPy does.
#[derive(Clone, Copy, Debug, Default)]
pub struct BitBuffer {
    bits: u32,
    left: u32,
}

/// High-level random `Generator` matching `numpy.random.Generator` backed by [`Pcg64`].
#[derive(Clone, Debug)]
pub struct Generator {
    pub rng: Pcg64,
    pub(crate) cached_norm: Option<f64>,
}

impl Generator {
    pub fn from_pcg64(rng: Pcg64) -> Self {
        Self {
            rng,
            cached_norm: None,
        }
    }

    pub fn from_u64(seed: u64) -> Self {
        Self::from_pcg64(Pcg64::from_u64(seed))
    }

    pub fn from_entropy() -> Self {
        Self::from_pcg64(Pcg64::from_seed_sequence(SeedSequence::from_words(
            None,
            Vec::new(),
            DEFAULT_POOL_SIZE,
        )))
    }

    pub fn spawn(&mut self, n_children: usize) -> Vec<Generator> {
        self.rng
            .seed_seq
            .spawn(n_children)
            .into_iter()
            .map(|ss| Generator::from_pcg64(Pcg64::from_seed_sequence(ss)))
            .collect()
    }

    pub fn bytes(&mut self, len: usize) -> Vec<u8> {
        let mut buf = vec![0u8; len];
        self.rng.fill_bytes(&mut buf);
        buf
    }

    pub(crate) fn random_f64(&mut self, shape: &[usize]) -> Result<Array<f64>> {
        let n: usize = shape.iter().product();
        let data: Vec<f64> = (0..n).map(|_| self.rng.next_f64()).collect();
        Array::from_vec(data, shape)
    }

    pub(crate) fn random_f32(&mut self, shape: &[usize]) -> Result<Array<f32>> {
        let n: usize = shape.iter().product();
        let data: Vec<f32> = (0..n).map(|_| self.rng.next_f32()).collect();
        Array::from_vec(data, shape)
    }

    pub fn integers_i64(&mut self, low: i64, high: i64, endpoint: bool) -> Result<i64> {
        let diff = high.checked_sub(low).ok_or(Error::InvalidValue)?;
        let span = if endpoint {
            if diff < 0 {
                return Err(Error::InvalidValue);
            }
            diff as u64
        } else {
            if diff <= 0 {
                return Err(Error::InvalidValue);
            }
            (diff - 1) as u64
        };
        let offset = self.rng.bounded_u64(span);
        Ok(low.wrapping_add_unsigned(offset))
    }

    pub fn integers_u64(&mut self, low: u64, high: u64, endpoint: bool) -> Result<u64> {
        let span = if endpoint {
            high.checked_sub(low).ok_or(Error::InvalidValue)?
        } else {
            let d = high.checked_sub(low).ok_or(Error::InvalidValue)?;
            if d == 0 {
                return Err(Error::InvalidValue);
            }
            d - 1
        };
        Ok(low + self.rng.bounded_u64(span))
    }

    /// Partial Fisher-Yates / permutation of `0..n` into `out` indices of length `k <= n`.
    pub fn permute_indices(&mut self, n: usize, k: usize, out: &mut [usize]) {
        let mut pool: Vec<usize> = (0..n).collect();
        for i in 0..k {
            let j = i + self.rng.bounded_u64((n - 1 - i) as u64) as usize;
            pool.swap(i, j);
            out[i] = pool[i];
        }
    }

    /// Generates `k` sampled indices from `0..n` without or with replacement and optional weights.
    pub fn choice_indices(
        &mut self,
        n: usize,
        k: usize,
        replace: bool,
        p: Option<&[f64]>,
    ) -> Result<Vec<usize>> {
        if n == 0 || (!replace && k > n) {
            return Err(Error::InvalidValue);
        }
        let mut out = Vec::with_capacity(k);
        if let Some(probs) = p {
            if probs.len() != n {
                return Err(Error::ShapeMismatch);
            }
            let mut sum = 0.0f64;
            for &w in probs {
                if !w.is_finite() || w < 0.0 {
                    return Err(Error::InvalidValue);
                }
                sum += w;
            }
            if (sum - 1.0).abs() > 1e-8 || sum == 0.0 {
                return Err(Error::InvalidValue);
            }
            if replace {
                let mut cdf = Vec::with_capacity(n);
                let mut acc = 0.0;
                for &w in probs {
                    acc += w / sum;
                    cdf.push(acc);
                }
                if let Some(last) = cdf.last_mut() {
                    *last = 1.0;
                }
                for _ in 0..k {
                    let u = self.rng.next_f64();
                    let idx = cdf.partition_point(|&c| c <= u).min(n - 1);
                    out.push(idx);
                }
            } else {
                let nonzero = probs.iter().filter(|&&w| w > 0.0).count();
                if k > nonzero {
                    return Err(Error::InvalidValue);
                }
                let mut remaining = probs.to_vec();
                let mut rem_sum = sum;
                for _ in 0..k {
                    let target = self.rng.next_f64() * rem_sum;
                    let mut acc = 0.0;
                    let mut chosen = n - 1;
                    for (idx, &w) in remaining.iter().enumerate() {
                        if w <= 0.0 {
                            continue;
                        }
                        acc += w;
                        chosen = idx;
                        if acc >= target {
                            break;
                        }
                    }
                    rem_sum -= remaining[chosen];
                    remaining[chosen] = 0.0;
                    out.push(chosen);
                }
            }
        } else if replace {
            for _ in 0..k {
                out.push(self.rng.bounded_u64((n - 1) as u64) as usize);
            }
        } else {
            out.resize(k, 0);
            if k <= n / 4 && n > 128 {
                // Floyd's/HashSet-like rejection sampling avoids O(n) allocation when `k << n`.
                let mut used = std::collections::HashSet::with_capacity(k);
                let mut picked = Vec::with_capacity(k);
                while picked.len() < k {
                    let cand = self.rng.bounded_u64((n - 1) as u64) as usize;
                    if used.insert(cand) {
                        picked.push(cand);
                    }
                }
                return Ok(picked);
            }
            self.permute_indices(n, k, &mut out);
        }
        Ok(out)
    }

    // ---------------------------------------------------------------------
    // Discrete distributions (9 methods)
    // ---------------------------------------------------------------------

    pub fn bernoulli(&mut self, p: f64) -> bool {
        self.rng.next_f64() < p
    }

    /// Binomial(`n`, `p`) using direct summation for small `n * p` and BTPE for `n * p >= 10`.
    pub fn binomial(&mut self, n: i64, p: f64) -> Result<i64> {
        if n < 0 || !p.is_finite() || !(0.0..=1.0).contains(&p) {
            return Err(Error::InvalidValue);
        }
        if n == 0 || p == 0.0 {
            return Ok(0);
        }
        if p == 1.0 {
            return Ok(n);
        }
        let flipped = p > 0.5;
        let pp = if flipped { 1.0 - p } else { p };
        let res = if (n as f64) * pp < 30.0 {
            // Waiting-time geometric/inversion exact loop (exact for small mean).
            let q = 1.0 - pp;
            let mut s = 0.0;
            let mut a = q.powf(n as f64);
            let u = self.rng.next_f64();
            let mut x = 0i64;
            let r = pp / q;
            while u > s && x < n {
                s += a;
                if u <= s {
                    break;
                }
                x += 1;
                a *= r * ((n - x + 1) as f64) / (x as f64);
            }
            x
        } else {
            // BTPE (Kachitvichyanukul & Schmeiser 1988).
            let n_f = n as f64;
            let q = 1.0 - pp;
            let fm = n_f * pp + pp;
            let m = fm.floor() as i64;
            let p1 = (2.195 * (n_f * pp * q).sqrt() - 4.6 * q).floor() + 0.5;
            let xm = m as f64 + 0.5;
            let xl = xm - p1;
            let xr = xm + p1;
            let c = 0.134 + 20.5 / (15.3 + m as f64);
            let a = (fm - xl) / (fm - xl * pp);
            let laml = a * (1.0 + 0.5 * a);
            let a = (xr - fm) / (xr * q);
            let lamr = a * (1.0 + 0.5 * a);
            let p2 = p1 * (1.0 + 2.0 * c);
            let p3 = p2 + c / laml;
            let p4 = p3 + c / lamr;
            let npq = n_f * pp * q;
            loop {
                let mut u = self.rng.next_f64() * p4;
                let mut v = self.rng.next_f64();
                let y: i64;
                if u <= p1 {
                    y = (xm - p1 * v + u).floor() as i64;
                    break y;
                } else if u <= p2 {
                    let x = xl + (u - p1) / c;
                    v = v * c + 1.0 - (m as f64 - x + 0.5).abs() / p1;
                    if v > 1.0 || v <= 0.0 {
                        continue;
                    }
                    y = x.floor() as i64;
                } else if u <= p3 {
                    let y_cand = (xl + v.ln() / laml).floor() as i64;
                    if y_cand < 0 {
                        continue;
                    }
                    v = v * (u - p2) * laml;
                    y = y_cand;
                } else {
                    let y_cand = (xr - v.ln() / lamr).floor() as i64;
                    if y_cand > n {
                        continue;
                    }
                    v = v * (u - p3) * lamr;
                    y = y_cand;
                }
                let k = (y - m).abs();
                if k <= 20 || (k as f64) >= 0.5 * npq - 1.0 {
                    let mut f = 1.0;
                    if m < y {
                        for i in (m + 1)..=y {
                            f *= (n_f - i as f64 + 1.0) * pp / ((i as f64) * q);
                        }
                    } else if m > y {
                        for i in (y + 1)..=m {
                            f /= (n_f - i as f64 + 1.0) * pp / ((i as f64) * q);
                        }
                    }
                    if v <= f {
                        break y;
                    }
                } else {
                    let rho = (k as f64 / npq)
                        * ((k as f64 * (k as f64 / 3.0 + 0.625) + 1.0 / 6.0) / npq + 0.5);
                    let t = -((k * k) as f64) / (2.0 * npq);
                    let log_v = v.ln();
                    if log_v < t - rho {
                        break y;
                    }
                    if log_v <= t + rho {
                        let y1 = y as f64 + 1.0;
                        let r1 = n_f - m as f64 + 1.0;
                        let g1 = n_f - y as f64 + 1.0;
                        let log_accept = xm * (fm / xm).ln()
                            + (n_f - m as f64 + 0.5) * ((n_f - fm) / r1).ln()
                            + (y as f64 - m as f64) * (pp * r1 / (q * fm)).ln()
                            + stirling(m as f64 + 1.0)
                            + stirling(r1)
                            - stirling(y1)
                            - stirling(g1);
                        if log_v <= log_accept {
                            break y;
                        }
                    }
                }
                let _ = &mut u;
            }
        };
        Ok(if flipped { n - res } else { res })
    }

    pub fn geometric(&mut self, p: f64) -> Result<i64> {
        if !p.is_finite() || p <= 0.0 || p > 1.0 {
            return Err(Error::InvalidValue);
        }
        if p == 1.0 {
            return Ok(1);
        }
        let log_q = (-p).ln_1p();
        let u = 1.0 - self.rng.next_f64();
        Ok((u.ln() / log_q).floor() as i64 + 1)
    }

    pub fn hypergeometric(&mut self, ngood: i64, nbad: i64, nsample: i64) -> Result<i64> {
        if ngood < 0 || nbad < 0 || nsample < 0 || nsample > ngood + nbad {
            return Err(Error::InvalidValue);
        }
        let tot = ngood + nbad;
        if nsample == 0 || ngood == 0 {
            return Ok(0);
        }
        if nsample == tot || nbad == 0 {
            return Ok(nsample.min(ngood));
        }
        let mut good = ngood;
        let mut total = tot;
        let mut rem = nsample;
        let mut hits = 0i64;
        if rem > total / 2 {
            // Sample the complement.
            let comp = self.hypergeometric(ngood, nbad, total - rem)?;
            return Ok(ngood - comp);
        }
        if rem <= 10_000 {
            while rem > 0 && good > 0 && good < total {
                let u = self.rng.bounded_u64((total - 1) as u64) as i64;
                if u < good {
                    hits += 1;
                    good -= 1;
                }
                total -= 1;
                rem -= 1;
            }
            if rem > 0 && good == total {
                hits += rem;
            }
            return Ok(hits);
        }
        // HRUA rejection for large sample sizes.
        let m = good.min(rem);
        let p = good as f64 / total as f64;
        let q = 1.0 - p;
        let mean = rem as f64 * p;
        let d4 = 1.715_527_769_921_413_5;
        let d5 = 0.898_916_162_058_898_8;
        let fak = 1.0 - rem as f64 / total as f64;
        let b = (mean + d4 * (rem as f64 * p * q * fak).sqrt()).floor();
        let u_lim = p * rem as f64 * q * fak;
        let c = 2.0 * (u_lim + 0.5).sqrt();
        let h = log_gamma(good as f64 + 1.0)
            + log_gamma(nbad as f64 + 1.0)
            + log_gamma(rem as f64 + 1.0)
            + log_gamma((total - rem) as f64 + 1.0)
            - log_gamma(total as f64 + 1.0);
        let d = (mean - d5 * c).floor();
        let _ = b;
        loop {
            let u = self.rng.next_f64();
            if u == 0.0 {
                continue;
            }
            let z = (self.rng.next_f64() - 0.5) * c / u + mean;
            if z < 0.0 || z > (m as f64 + 1.0) {
                continue;
            }
            let k = z.floor() as i64;
            if k < 0 || k > m || (rem - k) > nbad {
                continue;
            }
            let t = h
                - log_gamma(k as f64 + 1.0)
                - log_gamma((good - k) as f64 + 1.0)
                - log_gamma((rem - k) as f64 + 1.0)
                - log_gamma((nbad - rem + k) as f64 + 1.0);
            if u.ln() <= t {
                let _ = d;
                return Ok(k);
            }
        }
    }

    pub fn logseries(&mut self, p: f64) -> Result<i64> {
        if !p.is_finite() || p <= 0.0 || p >= 1.0 {
            return Err(Error::InvalidValue);
        }
        let r = (-p).ln_1p();
        loop {
            let v = self.rng.next_f64();
            if v >= p {
                return Ok(1);
            }
            let u = self.rng.next_f64();
            let q = -(u * r).exp_m1();
            if v <= q * q {
                if v <= 0.0 || q <= 0.0 {
                    continue;
                }
                return Ok((1.0 + (v.ln() / q.ln())).floor() as i64);
            }
            if v >= q {
                return Ok(1);
            }
            return Ok(2);
        }
    }

    pub fn multinomial(&mut self, n: i64, pvals: &[f64]) -> Result<Vec<i64>> {
        if n < 0 {
            return Err(Error::InvalidValue);
        }
        let mut sum = 0.0;
        for &p in pvals {
            if !p.is_finite() || !(0.0..=1.0).contains(&p) {
                return Err(Error::InvalidValue);
            }
            sum += p;
        }
        if sum > 1.0 + 1e-12 {
            return Err(Error::InvalidValue);
        }
        let k = pvals.len();
        let mut out = vec![0i64; k];
        if k == 0 || n == 0 {
            return Ok(out);
        }
        let mut rem_n = n;
        let mut rem_p = 1.0f64;
        for i in 0..k - 1 {
            if rem_n == 0 {
                break;
            }
            let p = (pvals[i] / rem_p).clamp(0.0, 1.0);
            let drew = self.binomial(rem_n, p)?;
            out[i] = drew;
            rem_n -= drew;
            rem_p -= pvals[i];
            if rem_p <= 0.0 {
                break;
            }
        }
        out[k - 1] = rem_n;
        Ok(out)
    }

    pub fn multivariate_hypergeometric(
        &mut self,
        colors: &[i64],
        nsample: i64,
    ) -> Result<Vec<i64>> {
        let mut total = 0i64;
        for &c in colors {
            if c < 0 {
                return Err(Error::InvalidValue);
            }
            total = total.checked_add(c).ok_or(Error::InvalidValue)?;
        }
        if nsample < 0 || nsample > total {
            return Err(Error::InvalidValue);
        }
        let mut out = vec![0i64; colors.len()];
        if colors.is_empty() || nsample == 0 {
            return Ok(out);
        }
        let mut rem_sample = nsample;
        let mut rem_total = total;
        for (i, &c) in colors.iter().enumerate() {
            if rem_sample == 0 {
                break;
            }
            if i + 1 == colors.len() {
                out[i] = rem_sample;
                break;
            }
            let drew = self.hypergeometric(c, rem_total - c, rem_sample)?;
            out[i] = drew;
            rem_sample -= drew;
            rem_total -= c;
        }
        Ok(out)
    }

    pub fn negative_binomial(&mut self, n: f64, p: f64) -> Result<i64> {
        if !n.is_finite() || n <= 0.0 || !p.is_finite() || p <= 0.0 || p > 1.0 {
            return Err(Error::InvalidValue);
        }
        if p == 1.0 {
            return Ok(0);
        }
        let y = self.standard_gamma(n)? * ((1.0 - p) / p);
        if y > 1e18 {
            return Err(Error::InvalidValue);
        }
        self.poisson(y)
    }

    pub fn poisson(&mut self, lam: f64) -> Result<i64> {
        if !lam.is_finite() || lam < 0.0 {
            return Err(Error::InvalidValue);
        }
        if lam == 0.0 {
            return Ok(0);
        }
        if lam < 10.0 {
            let enlam = (-lam).exp();
            let mut x = 0i64;
            let mut prod = 1.0;
            loop {
                prod *= self.rng.next_f64();
                if prod > enlam {
                    x += 1;
                } else {
                    return Ok(x);
                }
            }
        } else {
            // PTRS algorithm (Hormann 1993) used in NumPy.
            let slam = lam.sqrt();
            let loglam = lam.ln();
            let b = 0.931 + 2.53 * slam;
            let a = -0.059 + 0.02483 * b;
            let invalpha = 1.1239 + 1.1328 / (b - 3.4);
            let vr = 0.9277 - 3.6224 / (b - 2.0);
            loop {
                let u = self.rng.next_f64() - 0.5;
                let v = self.rng.next_f64();
                let us = 0.5 - u.abs();
                let k = ((2.0 * a / us + b) * u + lam + 0.43).floor() as i64;
                if (us >= 0.07) && (v <= vr) {
                    return Ok(k);
                }
                if k < 0 || ((us < 0.013) && (v > us)) {
                    continue;
                }
                let lhs = (v * invalpha / (a / (us * us) + b)).ln();
                let rhs = -lam + (k as f64) * loglam - log_gamma(k as f64 + 1.0);
                if lhs <= rhs {
                    return Ok(k);
                }
            }
        }
    }

    pub fn zipf(&mut self, a: f64) -> Result<i64> {
        if !a.is_finite() || a <= 1.0 {
            return Err(Error::InvalidValue);
        }
        let am1 = a - 1.0;
        let b = 2.0_f64.powf(am1);
        loop {
            let u = 1.0 - self.rng.next_f64();
            let v = self.rng.next_f64();
            let x_f = (u.powf(-1.0 / am1)).floor();
            if x_f > (i64::MAX as f64) || x_f < 1.0 {
                continue;
            }
            let x = x_f as i64;
            let t = (1.0 + 1.0 / x_f).powf(am1);
            if v * x_f * (t - 1.0) / (b - 1.0) <= t / b {
                return Ok(x);
            }
        }
    }
}

/// Lanczos log-gamma approximation accurate to ~1e-15 for `x > 0`.
pub(crate) fn log_gamma(x: f64) -> f64 {
    const COEF: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if x < 0.5 {
        return std::f64::consts::PI.ln()
            - (std::f64::consts::PI * x).sin().ln()
            - log_gamma(1.0 - x);
    }
    let z = x - 1.0;
    let mut sum = COEF[0];
    for (i, &c) in COEF.iter().enumerate().skip(1) {
        sum += c / (z + i as f64);
    }
    let t = z + 7.5;
    0.5 * (2.0 * std::f64::consts::PI).ln() + (z + 0.5) * t.ln() - t + sum.ln()
}

fn stirling(x: f64) -> f64 {
    let x2 = x * x;
    (13860.0 - (462.0 - (132.0 - (99.0 - 140.0 / x2) / x2) / x2) / x2) / (166_320.0 * x)
}
