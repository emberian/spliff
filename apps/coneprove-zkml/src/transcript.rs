//! Pure-Rust BLAKE3 Fiat-Shamir Transcript + Xoshiro256** PRG +
//! Single-Shot Multi-Scale Lyubashevsky Discrete-Gaussian Rejection Sampler (`M_rej ≈ 2.728`).

pub const BLAKE3_IV: [u32; 8] = [
    0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A,
    0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19,
];

pub const BLAKE3_MSG_PERM: [usize; 16] = [
    2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8,
];

/// Lyubashevsky (Eurocrypt 2012, Thm 4.6) Gaussian slack parameter alpha = 12.0
/// -> M_rej = exp(12 / alpha + 1 / (2 * alpha^2)) = exp(1 + 1/288) = 2.727747...
pub const LYUB_ALPHA: f64 = 12.0;
pub const LYUB_M_REJ: f64 = 2.727747254079789;

#[inline(always)]
fn g(s: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize, mx: u32, my: u32) {
    s[a] = s[a].wrapping_add(s[b]).wrapping_add(mx);
    s[d] = (s[d] ^ s[a]).rotate_right(16);
    s[c] = s[c].wrapping_add(s[d]);
    s[b] = (s[b] ^ s[c]).rotate_right(12);
    s[a] = s[a].wrapping_add(s[b]).wrapping_add(my);
    s[d] = (s[d] ^ s[a]).rotate_right(8);
    s[c] = s[c].wrapping_add(s[d]);
    s[b] = (s[b] ^ s[c]).rotate_right(7);
}

#[inline(always)]
fn round(s: &mut [u32; 16], m: &[u32; 16]) {
    g(s, 0, 4, 8, 12, m[0], m[1]);
    g(s, 1, 5, 9, 13, m[2], m[3]);
    g(s, 2, 6, 10, 14, m[4], m[5]);
    g(s, 3, 7, 11, 15, m[6], m[7]);
    g(s, 0, 5, 10, 15, m[8], m[9]);
    g(s, 1, 6, 11, 12, m[10], m[11]);
    g(s, 2, 7, 8, 13, m[12], m[13]);
    g(s, 3, 4, 9, 14, m[14], m[15]);
}

#[inline(always)]
fn permute(m: &mut [u32; 16]) {
    let mut p = [0u32; 16];
    for i in 0..16 {
        p[i] = m[BLAKE3_MSG_PERM[i]];
    }
    *m = p;
}

#[inline]
pub fn blake3_compress(
    cv: &[u32; 8],
    block_words: &[u32; 16],
    counter: u64,
    block_len: u32,
    flags: u32,
) -> [u32; 16] {
    let mut s = [
        cv[0], cv[1], cv[2], cv[3], cv[4], cv[5], cv[6], cv[7],
        BLAKE3_IV[0], BLAKE3_IV[1], BLAKE3_IV[2], BLAKE3_IV[3],
        counter as u32, (counter >> 32) as u32, block_len, flags,
    ];
    let mut m = *block_words;
    round(&mut s, &m); permute(&mut m);
    round(&mut s, &m); permute(&mut m);
    round(&mut s, &m); permute(&mut m);
    round(&mut s, &m); permute(&mut m);
    round(&mut s, &m); permute(&mut m);
    round(&mut s, &m); permute(&mut m);
    round(&mut s, &m);
    for i in 0..8 {
        s[i] ^= s[i + 8];
        s[i + 8] ^= cv[i];
    }
    s
}

#[derive(Clone)]
pub struct Transcript {
    cv: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    counter: u64,
}

impl Transcript {
    pub fn new(domain: &[u8]) -> Self {
        let mut tr = Self {
            cv: BLAKE3_IV,
            buf: [0u8; 64],
            buf_len: 0,
            counter: 0,
        };
        tr.absorb_bytes(domain);
        tr
    }

    pub fn absorb_bytes(&mut self, mut data: &[u8]) {
        while !data.is_empty() {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                self.flush_block(0);
            }
        }
    }

    pub fn absorb_u32(&mut self, v: u32) {
        self.absorb_bytes(&v.to_le_bytes());
    }

    /// Fast direct-word BLAKE3 absorption (bit-for-bit identical to repeated `absorb_u32` on little-endian ARM64/x86_64).
    pub fn absorb_u32_slice(&mut self, mut words: &[u32]) {
        while !words.is_empty() && self.buf_len != 0 {
            self.absorb_u32(words[0]);
            words = &words[1..];
        }
        while words.len() >= 16 {
            let block: &[u32; 16] = words[..16].try_into().unwrap();
            let out = blake3_compress(&self.cv, block, self.counter, 64, 0);
            self.cv.copy_from_slice(&out[..8]);
            self.counter += 1;
            words = &words[16..];
        }
        for &w in words {
            self.absorb_u32(w);
        }
    }

    pub fn absorb_u64(&mut self, v: u64) {
        self.absorb_bytes(&v.to_le_bytes());
    }

    pub fn absorb_i64(&mut self, v: i64) {
        self.absorb_bytes(&v.to_le_bytes());
    }

    pub fn absorb_i128(&mut self, v: i128) {
        self.absorb_bytes(&v.to_le_bytes());
    }

    fn flush_block(&mut self, flags: u32) {
        let mut words = [0u32; 16];
        for i in 0..16 {
            words[i] = u32::from_le_bytes(self.buf[i * 4..(i + 1) * 4].try_into().unwrap());
        }
        let out = blake3_compress(&self.cv, &words, self.counter, self.buf_len as u32, flags);
        self.cv.copy_from_slice(&out[..8]);
        self.buf = [0u8; 64];
        self.buf_len = 0;
        self.counter += 1;
    }

    pub fn squeeze_seed(&mut self, tag: &[u8]) -> [u8; 32] {
        self.absorb_bytes(tag);
        if self.buf_len > 0 {
            self.flush_block(1);
        } else {
            self.flush_block(2);
        }
        let mut out = [0u8; 32];
        for i in 0..8 {
            out[i * 4..(i + 1) * 4].copy_from_slice(&self.cv[i].to_le_bytes());
        }
        out
    }

    pub fn squeeze_prg(&mut self, tag: &[u8]) -> FastPrg {
        let seed = self.squeeze_seed(tag);
        FastPrg::from_seed(&seed)
    }
}

#[derive(Clone)]
pub struct FastPrg {
    s: [u64; 4],
}

impl FastPrg {
    pub fn from_seed(seed: &[u8; 32]) -> Self {
        let mut s = [0u64; 4];
        for i in 0..4 {
            s[i] = u64::from_le_bytes(seed[i * 8..(i + 1) * 8].try_into().unwrap());
        }
        if s == [0; 4] {
            s[0] = 0x9E37_79B9_7F4A_7C15;
        }
        let mut p = Self { s };
        for _ in 0..4 {
            p.next_u64();
        }
        p
    }

    pub fn from_domain(domain: &[u8], idx: u64) -> Self {
        let mut tr = Transcript::new(domain);
        tr.absorb_u64(idx);
        let seed = tr.squeeze_seed(b"prg");
        Self::from_seed(&seed)
    }

    #[inline(always)]
    pub fn next_u64(&mut self) -> u64 {
        let result = (self.s[1].wrapping_mul(5)).rotate_left(7).wrapping_mul(9);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    /// Open-interval uniform (0, 1) with 53 bits of IEEE-754 mantissa precision.
    #[inline(always)]
    pub fn next_f64_open01(&mut self) -> f64 {
        let u = (self.next_u64() >> 11) as f64 + 0.5;
        u * (1.0 / ((1u64 << 53) as f64))
    }

    /// Exact uniform sample over symmetric INT8 [-127, 127] (|S| = 255, zero mean).
    #[inline(always)]
    pub fn next_sym_i8(&mut self) -> i8 {
        loop {
            let b = (self.next_u64() & 0xFF) as i8;
            if b != i8::MIN {
                return b;
            }
        }
    }

    /// Exact uniform sample over nonzero symmetric INT8 [-127, 127] \ {0} (|S| = 254).
    #[inline(always)]
    pub fn next_nonzero_c11(&mut self) -> i16 {
        loop {
            let b = self.next_sym_i8();
            if b != 0 {
                return b as i16;
            }
        }
    }

    /// Exact uniform sample over symmetric INT4 [-8, 7] for secret quantized weights.
    #[inline(always)]
    pub fn next_int4(&mut self) -> i8 {
        ((self.next_u64() & 0xF) as i8) - 8
    }

    /// Pair of independent rounded discrete Gaussian samples `round(N(0, sigma^2))` via Box-Muller.
    #[inline]
    pub fn sample_discrete_gaussian_pair(&mut self, sigma: f64) -> (i64, i64) {
        let u1 = self.next_f64_open01();
        let u2 = self.next_f64_open01();
        let r = (-2.0 * u1.ln()).sqrt() * sigma;
        let theta = core::f64::consts::TAU * u2;
        let g0 = (r * theta.cos()).round() as i64;
        let g1 = (r * theta.sin()).round() as i64;
        (g0, g1)
    }

    pub fn fill_discrete_gaussian(&mut self, out: &mut [i64], sigma: f64) {
        let mut i = 0usize;
        while i + 1 < out.len() {
            let (g0, g1) = self.sample_discrete_gaussian_pair(sigma);
            out[i] = g0;
            out[i + 1] = g1;
            i += 2;
        }
        if i < out.len() {
            let (g0, _) = self.sample_discrete_gaussian_pair(sigma);
            out[i] = g0;
        }
    }

    /// Single-shot multi-scale Lyubashevsky discrete-Gaussian rejection test across ALL layers combined!
    /// Each block `k` was masked with `z_k = v_k + m_k` where `m_k ~ D_{sigma_k}^{n_k}` and
    /// `sum_k ||v_k||_2^2 / sigma_k^2 <= 1 / alpha^2` (`alpha = 12.0`).
    /// Accepts with probability `min(1, exp(sum_k (-2 <z_k, v_k> + ||v_k||_2^2) / (2 sigma_k^2)) / M_rej)`.
    /// Expected trials = `M_rej ≈ 2.728` ONCE for the entire multi-layer model (zero `(2.7)^L` blowup!).
    pub fn accept_multiscale_gaussian_shift(&mut self, log_ratio_sum: f64) -> bool {
        let p_acc = (log_ratio_sum.exp() / LYUB_M_REJ).min(1.0);
        self.next_f64_open01() <= p_acc
    }
}
