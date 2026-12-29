//! Pure-Rust BLAKE3 compression + Fiat-Shamir Transcript + fast Xoshiro256** PRG
//! with exact rejection-sampled symmetric INT8 [-127, 127] and symmetric INT16 [-32767, 32767].

pub const BLAKE3_IV: [u32; 8] = [
    0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A,
    0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19,
];

pub const BLAKE3_MSG_PERM: [usize; 16] = [
    2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8,
];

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

    /// Exact uniform sample over symmetric INT16 [-32767, 32767] (|S| = 65535, zero mean).
    #[inline(always)]
    pub fn next_sym_i16(&mut self) -> i16 {
        loop {
            let v = (self.next_u64() & 0xFFFF) as i16;
            if v != i16::MIN {
                return v;
            }
        }
    }

    /// Exact uniform sample over symmetric [-bound, bound] for small bound <= 32767.
    #[inline(always)]
    pub fn next_sym_range(&mut self, bound: i16) -> i16 {
        let span = (2 * (bound as u32) + 1) as u64;
        let lim = (u64::MAX / span) * span;
        loop {
            let r = self.next_u64();
            if r < lim {
                return ((r % span) as i32 - (bound as i32)) as i16;
            }
        }
    }
}
