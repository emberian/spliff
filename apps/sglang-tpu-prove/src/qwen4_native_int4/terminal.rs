//! Standalone opening of one 4096-coordinate fold. The verifier checks the
//! sum of squares, a batched linear evaluation and a public or masked router
//! summary. The upstream trace-to-fold map needs private replay.
use crate::{hash, model::Model, request, ring::*, Digest, Result};

const DATA: usize = 64;
#[cfg(not(target_arch = "wasm32"))]
const N: usize = DATA * D;
const SECRET: usize = DATA + RANK;
const COLS: usize = SECRET + RANK;
const RESPONSE: usize = COLS * D;
const LOG: usize = 12;
const RICE: usize = 36;
const MAGIC: &[u8; 8] = b"Q4FOLD01";
pub const LIMIT: usize = 49152;
pub const PROBES: [usize; 23] = [
    0, 7, 8, 9, 10, 25, 42, 50, 111, 800, 5133, 10281, 10290, 10340, 10490, 10660, 10999, 11033,
    12001, 15913, 24999, 31875, 41411,
];

pub struct Verifier {
    pub model: Model,
    key: Vec<Ring>,
}
fn random(seed: &Digest) -> blake3::OutputReader {
    blake3::Hasher::new_keyed(seed).finalize_xof()
}
fn challenge(d: &Digest) -> [i64; D] {
    let mut r = random(&hash("unit", &[d]));
    std::array::from_fn(|_| loop {
        let mut b = [0];
        r.fill(&mut b);
        if b[0] != 255 {
            break (b[0] % 5) as i64 - 2;
        }
    })
}
fn eq6(r: &[u64]) -> Ring {
    let mut x = [0; D];
    x[0] = 1;
    for (j, &t) in r.iter().enumerate() {
        let n = 1 << j;
        for i in 0..n {
            x[i + n] = mul(x[i], t);
            x[i] = sub(x[i], x[i + n]);
        }
    }
    x
}
fn coin(tr: &mut blake3::Hasher, zero: u64, quad: u64) -> u64 {
    tr.update(&zero.to_le_bytes()).update(&quad.to_le_bytes());
    uniform(&mut tr.finalize_xof())
}
fn next(claim: u64, zero: u64, quad: u64, r: u64) -> u64 {
    add(
        zero,
        mul(r, add(sub(claim, add(zero, zero)), mul(sub(r, 1), quad))),
    )
}
fn parse_u64(buf: &mut &[u8]) -> Option<u64> {
    let (x, rest) = buf.split_at_checked(8)?;
    *buf = rest;
    let x = u64::from_le_bytes(x.try_into().ok()?);
    (x < P).then_some(x)
}
fn parse_rings(buf: &mut &[u8], n: usize) -> Option<Vec<Ring>> {
    let mut v = vec![[0; D]; n];
    for x in v.iter_mut().flatten() {
        *x = parse_u64(buf)?
    }
    Some(v)
}

fn unpack(mut b: &[u8]) -> Option<Vec<i64>> {
    let mut v = Vec::with_capacity(RESPONSE);
    let mut word = 0u64;
    let mut bits = 0;
    let mut norm = 0u128;
    for _ in 0..RESPONSE {
        while bits < RICE {
            let (x, t) = b.split_first()?;
            word |= (*x as u64) << bits;
            b = t;
            bits += 8
        }
        let lo = word & ((1 << RICE) - 1);
        word >>= RICE;
        bits -= RICE;
        let mut q = 0;
        loop {
            if bits == 0 {
                let (x, t) = b.split_first()?;
                b = t;
                word = *x as u64;
                bits = 8
            }
            let flag = word & 1;
            word >>= 1;
            bits -= 1;
            if flag == 0 {
                break;
            }
            q += 1;
            if q > 24 {
                return None;
            }
        }
        let zz = lo | (q << RICE);
        let x = (zz >> 1) as i64 ^ -((zz & 1) as i64);
        norm += (x as i128 * x as i128) as u128;
        v.push(x);
    }
    (b.is_empty() && word == 0 && norm <= (2 * RESPONSE as u128) << (2 * RICE)).then_some(v)
}

struct Statement {
    seed: Digest,
    // In masked mode only the sum of the first 256 entries is public.
    public: Option<[i64; 256]>,
    row_sum: i64,
    #[cfg(not(target_arch = "wasm32"))]
    factors: Vec<i64>,
}
impl Statement {
    fn new(m: &Model, req: &[u8], schedule: Option<&[u8]>, binding: &Digest) -> Result<Self> {
        request(req)?;
        let active = match schedule {
            Some(s) => m.scheduled(s)?.0,
            None => [0; 32],
        };
        let seed = hash(
            "statement",
            &[&m.root, req, &[schedule.is_some() as u8], &active, binding],
        );
        let mut r = random(&hash("rows", &[&seed]));
        let mut bytes = vec![0; 64 * m.scope.layers()];
        r.fill(&mut bytes);
        let factors: Vec<_> = bytes.iter().map(|&x| x as i8 as i64).collect();
        let row_sum = 8 * factors.iter().sum::<i64>();
        let public = schedule.map(|s| Self::summary(&factors, s));
        Ok(Self {
            seed,
            public,
            row_sum,
            #[cfg(not(target_arch = "wasm32"))]
            factors,
        })
    }
    fn summary(factors: &[i64], schedule: &[u8]) -> [i64; 256] {
        let mut a = [0; 256];
        for (row, &k) in schedule.chunks_exact(8).zip(factors) {
            for &e in row {
                a[e as usize] += k
            }
        }
        a
    }
    fn transcript(&self, cm: &[Ring], norm: u64) -> blake3::Hasher {
        let mut h = blake3::Hasher::new_keyed(&self.seed);
        h.update(&encode(cm)).update(&norm.to_le_bytes());
        h
    }
    // For data ring j, the constant coefficient of the product with
    // (a_0,-a_63,...,-a_1) is the inner product. Factor the point
    // into two six-variable tensors, without a trace-sized adjoint.
    fn linear(&self, tr: &mut blake3::Hasher, point: &[u64; LOG], eval: u64) -> (Vec<Ring>, u64) {
        tr.update(&eval.to_le_bytes());
        let mut r = tr.finalize_xof();
        let lo = eq6(&point[..6]);
        let hi = eq6(&point[6..]);
        let gamma = uniform(&mut r);
        // Entries 256..320 hold the signed sum of 8x8 bit Gram
        // matrices. For each bit column i, G_ii = sum_b W_bi.
        // Batch all eight diagonal ties after the vector commitment.
        let bit: [u64; 8] = std::array::from_fn(|_| uniform(&mut r));
        let mut rhs = if self.public.is_none() {
            add(eval, mul(gamma, signed(self.row_sum as i128)))
        } else {
            eval
        };
        let mut key = Vec::with_capacity(DATA);
        for (j, &u) in hi.iter().enumerate() {
            let mut a = [0; D];
            for (i, &v) in lo.iter().enumerate() {
                let mut c = mul(u, v);
                if j < 4 {
                    let tie = if let Some(expected) = &self.public {
                        let t = uniform(&mut r);
                        rhs = add(rhs, mul(t, signed(expected[D * j + i] as i128)));
                        t
                    } else {
                        gamma
                    };
                    c = add(c, tie);
                } else if j == 4 {
                    if i % 9 == 0 {
                        c = add(c, bit[i / 9])
                    }
                } else {
                    c = sub(c, bit[i % 8]);
                }
                if i == 0 {
                    a[0] = c
                } else {
                    a[D - i] = sub(0, c)
                }
            }
            transform(&mut a, false);
            key.push(a);
        }
        (key, rhs)
    }
}

impl Verifier {
    pub fn new(model: Model) -> Self {
        let mut xof = random(&hash("terminal-key", &[]));
        let key = expand(&mut xof, RANK * SECRET);
        Self { model, key }
    }
    fn map(&self, x: &[i64], linear: Option<&[Ring]>) -> Vec<Ring> {
        let mut out = Vec::with_capacity(RANK + 1);
        let v: Vec<_> = x.chunks_exact(D).map(slots).collect();
        for (i, key) in self.key.chunks_exact(SECRET).enumerate() {
            let mut y = inner(key, &v[..SECRET]);
            for (b, &e) in y.iter_mut().zip(&v[SECRET + i]) {
                *b = add(*b, e)
            }
            out.push(y);
        }
        if let Some(k) = linear {
            out.push(inner(k, &v[..DATA]))
        }
        out
    }
    pub fn check(&self, req: &[u8], schedule: Option<&[u8]>, proof: &[u8]) -> bool {
        self.parse(req, schedule, proof).is_some()
    }
    fn parse(&self, req: &[u8], schedule: Option<&[u8]>, proof: &[u8]) -> Option<()> {
        if proof.len() > LIMIT {
            return None;
        }
        let bytes = proof.strip_prefix(MAGIC)?;
        let (h, mut rest) = bytes.split_at_checked(34)?;
        if h[0] as usize != self.model.scope.layers() || h[1] != schedule.is_some() as u8 {
            return None;
        }
        let st = Statement::new(&self.model, req, schedule, h[2..].try_into().ok()?).ok()?;
        let mut cm = parse_rings(&mut rest, RANK)?;
        let mut claim = parse_u64(&mut rest)?;
        let mut tr = st.transcript(&cm, claim);
        let mut point = [0; LOG];
        for r in &mut point {
            let z = parse_u64(&mut rest)?;
            let q = parse_u64(&mut rest)?;
            *r = coin(&mut tr, z, q);
            claim = next(claim, z, q, *r);
        }
        let eval = parse_u64(&mut rest)?;
        if mul(eval, eval) != claim {
            return None;
        }
        let (key, rhs) = st.linear(&mut tr, &point, eval);
        let linear = parse_rings(&mut rest, 1)?;
        let mut poly = linear[0];
        transform(&mut poly, true);
        if poly[0] != rhs {
            return None;
        }
        tr.update(&encode(&linear));
        cm.extend(linear);
        let (digest, body) = rest.split_at_checked(32)?;
        let response = unpack(body)?;
        let c = slots(&challenge(digest.try_into().ok()?));
        let mut y = self.map(&response, Some(&key));
        for (v, t) in y.iter_mut().zip(cm) {
            let p = inner(&[t], &[c]);
            for (a, b) in v.iter_mut().zip(p) {
                *a = sub(*a, b)
            }
        }
        let expected = hash("response", &[tr.finalize().as_bytes(), &encode(&y)]);
        (digest == expected).then_some(())
    }
}

#[cfg(not(target_arch = "wasm32"))]
mod prover {
    use super::*;
    use crate::entropy;
    use rayon::prelude::*;
    // The online witness is a matrix of 472-byte panels. Compute
    // G = sum_p sign[p] * W_p^T W_p with W_p in {0,1}^{472 x 8}.
    // The signed histogram avoids 64 products per input byte. The
    // activation contraction below is independent of the histogram.
    pub(super) fn contract(data: &[u8], seed: &Digest) -> Vec<i64> {
        const BYTES: usize = (N - 320) / 8;
        let mut signs = vec![0; data.len().div_ceil(BYTES)];
        random(seed).fill(&mut signs);
        let mut z = data
            .par_chunks(512 * BYTES)
            .enumerate()
            .fold(
                || vec![0i64; N + 256],
                |mut a, (i, stripe)| {
                    for (b, &s) in stripe.chunks(BYTES).zip(&signs[i * 512..]) {
                        let sign = if s & 1 == 0 { 1 } else { -1 };
                        let (row, hist) = a.split_at_mut(N);
                        for (dst, &byte) in row[320..].chunks_exact_mut(8).zip(b) {
                            hist[byte as usize] += sign;
                            for (k, y) in dst.iter_mut().enumerate() {
                                *y += sign * i64::from(byte >> k & 1)
                            }
                        }
                    }
                    a
                },
            )
            .reduce(
                || vec![0; N + 256],
                |mut a, b| {
                    for (x, y) in a.iter_mut().zip(b) {
                        *x += y
                    }
                    a
                },
            );
        for b in 0..256 {
            let count = z[N + b];
            for i in 0..8 {
                for j in 0..8 {
                    if (b >> i) & (b >> j) & 1 != 0 {
                        z[256 + i * 8 + j] += count
                    }
                }
            }
        }
        z.truncate(N);
        z.resize(COLS * D, 0);
        z
    }
    fn pack(v: &[i64], out: &mut Vec<u8>) -> Result<()> {
        let mut word = 0u64;
        let mut bits = 0;
        for &a in v {
            let x = ((a as u64) << 1) ^ ((a >> 63) as u64);
            let q = (x >> RICE) as usize;
            if q > 24 {
                return Err("Rice overflow".into());
            }
            // Flush the remainder first so a long prefix never shifts by 64.
            for (v, n) in [(x & ((1 << RICE) - 1), RICE), ((1 << q) - 1, q + 1)] {
                word |= v << bits;
                bits += n;
                while bits >= 8 {
                    out.push(word as u8);
                    word >>= 8;
                    bits -= 8;
                }
            }
        }
        if bits != 0 {
            out.push(word as u8)
        }
        Ok(())
    }
    fn shift(x: &[i64], c: &[i64; D]) -> Vec<i64> {
        let mut z = vec![0; x.len()];
        for (dst, row) in z.chunks_exact_mut(D).zip(x.chunks_exact(D)) {
            for (j, &scale) in c.iter().enumerate() {
                for k in 0..D - j {
                    dst[k + j] += scale * row[k]
                }
                for k in D - j..D {
                    dst[k + j - D] -= scale * row[k]
                }
            }
        }
        z
    }
    // Same variable-time truncated Gaussian and rejection rule as the
    // PM60 reference. Response randomness is never stored for replay.
    struct Gaussian {
        r: blake3::OutputReader,
        cdf: [f64; 192],
    }
    impl Gaussian {
        const SIGMA: f64 = (1u64 << RICE) as f64;
        fn new() -> Result<Self> {
            let mut total = 0.;
            let mut cdf = std::array::from_fn(|j| {
                total += (-0.5 * (j * j) as f64 / 256.).exp();
                total
            });
            for v in &mut cdf {
                *v /= total
            }
            Ok(Self {
                r: random(&entropy()?),
                cdf,
            })
        }
        fn word(&mut self) -> u64 {
            let mut b = [0; 8];
            self.r.fill(&mut b);
            u64::from_le_bytes(b)
        }
        fn unit(&mut self) -> f64 {
            (self.word() >> 11) as f64 / (1u64 << 53) as f64
        }
        fn draw(&mut self) -> i64 {
            loop {
                let t = self.unit();
                let j = self.cdf.partition_point(|&x| x <= t);
                let x = ((j as i64) << (RICE - 4)) + (self.word() & ((1 << (RICE - 4)) - 1)) as i64;
                let y = x as f64 / Self::SIGMA;
                let prob =
                    (0.5 * ((j * j) as f64 / 256. - y * y)).exp() * if x == 0 { 0.5 } else { 1. };
                if self.unit() < prob {
                    return if self.word() & 1 == 0 { x } else { -x };
                }
            }
        }
    }
    impl Verifier {
        fn prefix(
            &self,
            req: &[u8],
            schedule: &[u8],
            public: bool,
            online: &[u8],
            salt: &Digest,
        ) -> Result<Prefix> {
            self.model.scheduled(schedule)?;
            if online.is_empty() || online.len() > 1 << 30 {
                return Err("invalid online witness length".into());
            }
            let binding = hash("private trace", &[salt, schedule, online]);
            let st = Statement::new(&self.model, req, public.then_some(schedule), &binding)?;
            let mut x = contract(online, &st.seed);
            x[..256].copy_from_slice(&Statement::summary(&st.factors, schedule));
            let mut blind = random(&hash("blinds", &[salt, &st.seed]));
            if !public {
                // Fresh zero-sum mask on the selector summary. This hides
                // raw IDs on the wire, with no claim of witness privacy.
                let mut prev = 0;
                for a in &mut x[..255] {
                    let mut b = [0; 2];
                    blind.fill(&mut b);
                    let next = i16::from_le_bytes(b) as i64;
                    *a += next - prev;
                    prev = next;
                }
                x[255] -= prev;
            }
            for a in &mut x[N..] {
                let mut b = [0];
                blind.fill(&mut b);
                *a = i64::from(b[0] & 1) - i64::from((b[0] >> 1) & 1)
            }
            let mut out = MAGIC.to_vec();
            out.extend([self.model.scope.layers() as u8, public as u8]);
            out.extend(binding);
            let cm = self.map(&x, None);
            out.extend(encode(&cm));
            let norm = x[..N]
                .iter()
                .map(|&v| i128::from(v) * i128::from(v))
                .sum::<i128>();
            if norm >= P as i128 {
                return Err("Gram wraps".into());
            }
            out.extend((norm as u64).to_le_bytes());
            let mut tr = st.transcript(&cm, norm as u64);
            let mut table: Vec<_> = x[..N].iter().map(|&v| signed(v as i128)).collect();
            let mut point = [0; LOG];
            let mut claim = norm as u64;
            for r in &mut point {
                let (mut zero, mut one, mut quad) = (0, 0, 0);
                for p in table.chunks_exact(2) {
                    let d = sub(p[1], p[0]);
                    zero = add(zero, mul(p[0], p[0]));
                    one = add(one, mul(p[1], p[1]));
                    quad = add(quad, mul(d, d))
                }
                if claim != add(zero, one) {
                    return Err("Gram endpoints".into());
                }
                out.extend(zero.to_le_bytes());
                out.extend(quad.to_le_bytes());
                *r = coin(&mut tr, zero, quad);
                claim = next(claim, zero, quad, *r);
                for i in 0..table.len() / 2 {
                    table[i] = add(table[2 * i], mul(*r, sub(table[2 * i + 1], table[2 * i])))
                }
                table.truncate(table.len() / 2);
            }
            let eval = table[0];
            out.extend(eval.to_le_bytes());
            let (linear, rhs) = st.linear(&mut tr, &point, eval);
            let v: Vec<_> = x[..N].chunks_exact(D).map(slots).collect();
            let a = inner(&linear, &v);
            let mut coeff = a;
            transform(&mut coeff, true);
            if coeff[0] != rhs || mul(eval, eval) != claim {
                return Err("Gram terminal tie".into());
            }
            tr.update(&encode(&[a]));
            out.extend(encode(&[a]));
            Ok(Prefix {
                out,
                x,
                linear,
                anchor: *tr.finalize().as_bytes(),
            })
        }
        pub fn replay(
            &self,
            req: &[u8],
            schedule: &[u8],
            public: bool,
            online: &[u8],
            salt: &Digest,
            proof: &[u8],
        ) -> Result<()> {
            let p = self.prefix(req, schedule, public, online, salt)?;
            if !proof.starts_with(&p.out) || !self.check(req, public.then_some(schedule), proof) {
                return Err("private replay mismatch".into());
            }
            Ok(())
        }
        pub fn open(
            &self,
            req: &[u8],
            schedule: &[u8],
            public: bool,
            online: &[u8],
        ) -> Result<(Vec<u8>, Digest)> {
            let salt = entropy()?;
            let Prefix {
                mut out,
                x,
                linear,
                anchor,
            } = self.prefix(req, schedule, public, online, &salt)?;
            let mut g = Gaussian::new()?;
            for _ in 0..256 {
                let y: Vec<_> = (0..RESPONSE).map(|_| g.draw()).collect();
                let d = hash(
                    "response",
                    &[&anchor, &encode(&self.map(&y, Some(&linear)))],
                );
                let mut z = shift(&x, &challenge(&d));
                let mut norm = 0i128;
                let mut delta = 0i128;
                for (v, w) in z.iter_mut().zip(y) {
                    norm += *v as i128 * *v as i128;
                    *v += w;
                    delta += w as i128 * w as i128 - *v as i128 * *v as i128;
                }
                let variance = Gaussian::SIGMA.powi(2);
                if norm as f64 * 12.25 > variance
                    || g.unit() > (delta as f64 / (2. * variance) - 2.).exp()
                {
                    continue;
                }
                out.extend(d);
                pack(&z, &mut out)?;
                return Ok((out, salt));
            }
            Err("Gaussian retry limit".into())
        }
    }
    struct Prefix {
        out: Vec<u8>,
        x: Vec<i64>,
        linear: Vec<Ring>,
        anchor: Digest,
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use crate::model::Scope;
    const REQ: &[u8] = include_bytes!("../../results/qwen4_35b_packet/qwen4_35b_64tok.req");
    #[test]
    fn folded_gram_matches_unpacked_columns() {
        let data: Vec<_> = (0..472 * 520 + 3).map(|i| (i * 23) as u8).collect();
        let z = prover::contract(&data, &[32; 32]);
        let mut s = vec![0; data.len().div_ceil(472)];
        random(&[32; 32]).fill(&mut s);
        let mut gram = [0i64; 64];
        for (row, d) in data.chunks(472).zip(s) {
            for b in row {
                for i in 0..8 {
                    for j in 0..8 {
                        gram[8 * i + j] +=
                            i64::from((b >> i) & (b >> j) & 1) * if d & 1 == 0 { 1 } else { -1 }
                    }
                }
            }
        }
        assert_eq!(&z[256..320], &gram);
        for i in 0..8 {
            assert_eq!(gram[i * 9], z[320 + i..N].iter().step_by(8).sum::<i64>())
        }
    }
    #[test]
    fn fold_replay_and_tamper() {
        let v = Verifier::new(Model::new(Scope::Full, [1; 32], vec![[2; 32]; 10240]));
        let mut s: Vec<u8> = (0..20480).map(|i| i as u8).collect();
        let raw = [0x87; 5043];
        for public in [false, true] {
            let (mut proof, salt) = v.open(REQ, &s, public, &raw).unwrap();
            let a = public.then_some(s.as_slice());
            v.replay(REQ, &s, public, &raw, &salt, &proof).unwrap();
            assert!(v
                .replay(REQ, &s, public, &raw[..4200], &salt, &proof)
                .is_err());
            for j in PROBES {
                proof[j] ^= 1;
                assert!(!v.check(REQ, a, &proof));
                proof[j] ^= 1
            }
            assert!(!v.check(REQ, a, &proof[..proof.len() - 1]));
            proof.push(0);
            assert!(!v.check(REQ, a, &proof));
            proof.pop();
            assert!(!v.check(REQ, (!public).then_some(s.as_slice()), &proof));
            s.swap(0, 1);
            assert!(v.replay(REQ, &s, public, &raw, &salt, &proof).is_err());
            s.swap(0, 1);
        }
    }
}
