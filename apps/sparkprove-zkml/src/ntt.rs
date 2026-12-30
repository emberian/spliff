//! Shared Ajtai matrix in the NTT basis of F_p[X]/(X^256+1).
//! The last twenty rings of each column are independent short blinders.
use crate::{field::*, transcript::*};
use rayon::prelude::*;
pub const D: usize = 256;
pub const RANK: usize = 7;
pub const C: usize = D * RANK;
// The blind rings beyond the rank are the Module-LWE secret that hides an
// image. Thirteen of them, the count the four-plane root layout rounds up to,
// keep security.py above its target. Nine did not.
pub const SECRET: usize = 13;
pub const BLIND: usize = (RANK + SECRET).next_multiple_of(4) * D;
pub type Image = Vec<u64>;
pub fn pad(n: usize) -> usize {
    n.next_multiple_of(D)
}
#[cfg(target_arch = "wasm32")]
pub fn hide(_: &mut Vec<i64>) {
    unreachable!("prover only")
}
#[cfg(not(target_arch = "wasm32"))]
pub fn hide(a: &mut Vec<i64>) {
    use crate::gaussian::{Masks, Width};
    let n = a.len();
    a.resize(n + BLIND, 0);
    Masks::new().fill_discrete_gaussian(&mut a[n..], Width::BASE);
}
pub fn twiddles() -> &'static [u64; D] {
    static Z: std::sync::OnceLock<[u64; D]> = std::sync::OnceLock::new();
    Z.get_or_init(|| {
        let w = (2..)
            .map(|i| pow(i, (P - 1) / 512))
            .find(|&v| pow(v, 256) == P - 1)
            .unwrap();
        std::array::from_fn(|i| pow(w, (i as u8).reverse_bits().into()))
    })
}
pub fn ntt(x: &[i64]) -> [u64; D] {
    let mut a = std::array::from_fn(|i| signed(x[i]));
    let z = twiddles();
    for k in 0..8 {
        let d = 128 >> k;
        for (j, pair) in a.chunks_exact_mut(2 * d).enumerate() {
            let w = z[(1 << k) + j];
            for t in 0..d {
                let v = mul(w, pair[t + d]);
                let u = pair[t];
                pair[t] = red(u + v);
                pair[t + d] = red(u + P - v);
            }
        }
    }
    a
}
pub(crate) fn transpose(a: &mut [F]) {
    let z = twiddles();
    for k in (0..8).rev() {
        let d = 128 >> k;
        for (j, pair) in a.chunks_exact_mut(2 * d).enumerate() {
            let w = z[(1 << k) + j];
            for t in 0..d {
                let (u, v) = (pair[t], pair[t + d]);
                pair[t] = u + v;
                pair[t + d] = (u - v).scale(w);
            }
        }
    }
}
// Expand equal-sized stripes independently. Domain-separate each one so
// rejection of a noncanonical sample can never consume the next stripe.
fn matrix(seed: &[u8; 32], n: usize) -> Vec<u64> {
    let mut out = vec![0; n];
    out.par_chunks_mut(8192).enumerate().for_each(|(i, dst)| {
        let child = blake3::keyed_hash(seed, &(i as u64).to_le_bytes());
        let mut rng = Coins::new(child.as_bytes());
        for v in dst {
            *v = rng.base();
        }
    });
    out
}
pub struct Key {
    pub n: usize,
    seed: [u8; 32],
    pub a: std::sync::Arc<Vec<u64>>,
}
impl Key {
    fn derive_seed(label: &str, n: usize) -> [u8; 32] {
        assert_eq!(n % D, 0);
        let mut h = blake3::Hasher::new_derive_key("sparkprove/ajtai7/61/v3");
        h.update(label.as_bytes());
        h.update(&(n as u64).to_le_bytes());
        *h.finalize().as_bytes()
    }
    pub fn new(label: &str, n: usize) -> Self {
        static CACHE: std::sync::OnceLock<
            std::sync::Mutex<std::collections::HashMap<[u8; 32], std::sync::Arc<Vec<u64>>>>,
        > = std::sync::OnceLock::new();
        let seed = Self::derive_seed(label, n);
        let map = CACHE.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()));
        if let Some(a) = map.lock().unwrap().get(&seed).cloned() {
            return Self { n, seed, a };
        }
        let a = std::sync::Arc::new(matrix(&seed, n * RANK));
        map.lock().unwrap().insert(seed, a.clone());
        Self { n, seed, a }
    }
    #[cfg(target_arch = "wasm32")]
    pub fn verifier(label: &str, n: usize) -> Self {
        let seed = Self::derive_seed(label, n);
        Self {
            n,
            seed,
            a: crate::cached_matrix(seed, n * RANK, matrix),
        }
    }
    #[cfg(not(target_arch = "wasm32"))]
    pub fn verifier(label: &str, n: usize) -> Self {
        let seed = Self::derive_seed(label, n);
        Self {
            n,
            seed,
            a: std::sync::Arc::new(Vec::new()),
        }
    }
    pub fn from_slice(n: usize, a: Vec<u64>) -> Self {
        Self {
            n,
            seed: [0; 32],
            a: std::sync::Arc::new(a),
        }
    }
    /// Stream the `8192`-word BLAKE3 key stripes directly into per-worker `u128`
    /// accumulators without allocating the multi-megabyte key matrix on the verifier.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn contract(&self, weights: &[F]) -> Vec<F> {
        assert_eq!(weights.len(), self.n / D);
        let total = self.n * RANK;
        if total == 0 {
            return vec![ZERO; C];
        }
        let stripes = total.div_ceil(8192);
        let workers = rayon::current_num_threads().max(1).min(stripes);
        let per_worker = stripes.div_ceil(workers);
        let seed = self.seed;
        let parts: Vec<Vec<F>> = (0..workers)
            .into_par_iter()
            .map(|tid| {
                let s0 = tid * per_worker;
                let s1 = (s0 + per_worker).min(stripes);
                let mut out = vec![ZERO; C];
                if s0 >= s1 {
                    return out;
                }
                let mut acc = vec![[0u128; 3]; C];
                let mut pending = 0usize;
                let flush = |acc: &mut [[u128; 3]], out: &mut [F]| {
                    for (dst, a) in out.iter_mut().zip(acc.iter_mut()) {
                        if (a[0] | a[1] | a[2]) != 0 {
                            *dst = *dst + F(a.map(reduce_u128));
                            *a = [0; 3];
                        }
                    }
                };
                for s_idx in s0..s1 {
                    let start = s_idx * 8192;
                    let end = (start + 8192).min(total);
                    let child = blake3::keyed_hash(&seed, &(s_idx as u64).to_le_bytes());
                    let mut rng = Coins::new(child.as_bytes());
                    let mut pos = start;
                    while pos < end {
                        let r = pos / C;
                        let j_start = pos % C;
                        let len = (C - j_start).min(end - pos);
                        let [u0, u1, u2] = weights[r].0.map(u128::from);
                        if (u0 | u1 | u2) == 0 {
                            for _ in 0..len {
                                let _ = rng.base();
                            }
                        } else {
                            for a in &mut acc[j_start..j_start + len] {
                                let x = rng.base() as u128;
                                a[0] += u0 * x;
                                a[1] += u1 * x;
                                a[2] += u2 * x;
                            }
                        }
                        pos += len;
                    }
                    pending += 1;
                    if pending == 6 {
                        flush(&mut acc, &mut out);
                        pending = 0;
                    }
                }
                if pending > 0 {
                    flush(&mut acc, &mut out);
                }
                out
            })
            .collect();
        let mut total_out = vec![ZERO; C];
        for part in parts {
            for (dst, v) in total_out.iter_mut().zip(part) {
                *dst += v;
            }
        }
        total_out
    }
    #[cfg(target_arch = "wasm32")]
    pub fn contract(&self, weights: &[F]) -> Vec<F> {
        crate::simd::contract(&self.a, 0, weights)
    }
    pub fn commit(&self, x: &[i64]) -> Image {
        self.commit_digits(x, false)
    }
    pub fn commit_digits(&self, x: &[i64], sparse: bool) -> Image {
        assert_eq!(self.n, x.len());
        let mut out = vec![0u128; C];
        for (m, s) in self.a.chunks_exact(C).zip(x.chunks_exact(D)) {
            if sparse && s.iter().all(|&x| x == 0) {
                continue;
            }
            let v = ntt(s);
            for j in 0..C {
                out[j] += u128::from(v[j % D]) * u128::from(m[j]);
            }
            if out[0] > (1u128 << 126) {
                for u in &mut out {
                    *u = u128::from(reduce_u128(*u));
                }
            }
        }
        out.into_iter().map(reduce_u128).collect()
    }
    // Transpose the actual commitment, including the short blind, into a
    // single random linear constraint. No secret data is read here.
    #[cfg(target_arch = "wasm32")]
    pub fn adjoint(&self, w: &[F]) -> Vec<F> {
        let mut out = vec![ZERO; self.n];
        crate::simd::adjoint(&self.a, w, &mut out);
        out
    }
    #[cfg(not(target_arch = "wasm32"))]
    pub fn adjoint(&self, w: &[F]) -> Vec<F> {
        let generated;
        let a: &[u64] = if self.a.is_empty() {
            assert_ne!(self.seed, [0; 32]);
            generated = matrix(&self.seed, self.n * RANK);
            &generated
        } else {
            &self.a
        };
        let mut out = vec![ZERO; self.n];
        out.par_chunks_mut(D)
            .zip(a.par_chunks_exact(C))
            .for_each(|(dst, m)| {
                for j in 0..C {
                    dst[j % D] += w[j].scale(m[j]);
                }
                transpose(dst);
            });
        out
    }
}
// Signed weight-48 challenges act by negacyclic convolution in coefficient
// space and pointwise multiplication on commitments.
pub struct Challenge {
    pub terms: Vec<(usize, i64)>,
    #[cfg(not(target_arch = "wasm32"))]
    pub freq: [u64; D],
}
impl Challenge {
    #[cfg(test)]
    pub fn draw(r: &mut Coins) -> Self {
        Self::batch(r, 1).pop().unwrap()
    }
    #[cfg(target_arch = "wasm32")]
    pub fn batch(r: &mut Coins, k: usize) -> Vec<Self> {
        (0..k)
            .map(|_| Self {
                terms: Self::sparse(r).0,
            })
            .collect()
    }
    #[cfg(target_arch = "wasm32")]
    pub fn frequency(&self) -> [u64; D] {
        let mut a = [0; D];
        for &(i, x) in &self.terms {
            a[i] = x;
        }
        ntt(&a)
    }
    #[cfg(not(target_arch = "wasm32"))]
    pub fn batch(r: &mut Coins, k: usize) -> Vec<Self> {
        // Preserve transcript consumption order, then transform independently.
        let draws: Vec<_> = (0..k).map(|_| Self::sparse(r)).collect();
        draws
            .into_par_iter()
            .map(|(terms, a)| Self {
                terms,
                freq: ntt(&a),
            })
            .collect()
    }
    fn sparse(r: &mut Coins) -> (Vec<(usize, i64)>, [i64; D]) {
        let mut a = [0; D];
        let mut terms = Vec::with_capacity(48);
        while terms.len() < 48 {
            let v = r.word();
            let j = v as usize % D;
            if a[j] != 0 {
                continue;
            }
            a[j] = 1 - 2 * ((v >> 8) & 1) as i64;
            terms.push((j, a[j]));
        }
        (terms, a)
    }
    #[cfg(test)]
    pub fn add(&self, x: &[i64], out: &mut [i64]) {
        self.add_digits(x, out, false)
    }
    #[cfg(test)]
    fn add_digits(&self, x: &[i64], out: &mut [i64], sparse: bool) {
        assert_eq!(x.len(), out.len());
        for (a, b) in x.chunks_exact(D).zip(out.chunks_exact_mut(D)) {
            if sparse && a.iter().all(|&x| x == 0) {
                continue;
            }
            for &(j, s) in &self.terms {
                for k in j..D {
                    b[k] += s * a[k - j];
                }
                for k in 0..j {
                    b[k] -= s * a[D + k - j];
                }
            }
        }
    }
    pub fn apply_f(&self, x: &[F], adj: bool) -> Vec<F> {
        let mut out = vec![ZERO; D];
        for &(j, s) in &self.terms {
            for k in 0..D {
                let t = (k + j) % D;
                let sign = if k + j >= D { -s } else { s };
                if adj {
                    out[k] += x[t].times(sign)
                } else {
                    out[t] += x[k].times(sign)
                }
            }
        }
        out
    }
}
pub fn fold(cols: &[Vec<i64>], c: &[Challenge], sparse: bool) -> Vec<i64> {
    let n = cols[0].len();
    assert_eq!(n % D, 0);
    let mut out = vec![0i64; n];
    out.par_chunks_exact_mut(D)
        .enumerate()
        .for_each(|(r, dst)| {
            let start = r * D;
            for (w, q) in cols.iter().zip(c) {
                let a = &w[start..start + D];
                if sparse && a.iter().all(|&x| x == 0) {
                    continue;
                }
                for &(j, s) in &q.terms {
                    for k in j..D {
                        dst[k] += s * a[k - j];
                    }
                    for k in 0..j {
                        dst[k] -= s * a[D + k - j];
                    }
                }
            }
        });
    out
}
#[test]
fn linear_maps() {
    let key = Key::new("test", D * 2);
    let mut rng = Coins::new(&[11; 32]);
    let weights = [rng.f(), rng.f()];
    let mut reference = vec![ZERO; C];
    for (a, &u) in key.a.chunks_exact(C).zip(&weights) {
        for (dst, &x) in reference.iter_mut().zip(a) {
            *dst += u.scale(x);
        }
    }
    assert_eq!(Key::verifier("test", D * 2).contract(&weights), reference);
    let c = Challenge::draw(&mut rng);
    let x: Vec<_> = (0..D * 2)
        .map(|_| (rng.word() % 501) as i64 - 250)
        .collect();
    let a = key.commit(&x);
    let mut y = vec![0; x.len()];
    c.add(&x, &mut y);
    for (j, b) in key.commit(&y).into_iter().enumerate() {
        assert_eq!(b, mul(a[j], c.freq[j % D]));
    }
    let w: Vec<_> = (0..C).map(|_| rng.f()).collect();
    assert_eq!(Key::verifier("test", D * 2).adjoint(&w), key.adjoint(&w));
    assert_eq!(
        w.iter().zip(a).fold(ZERO, |s, (f, v)| s + f.scale(v)),
        key.adjoint(&w)
            .iter()
            .zip(x)
            .fold(ZERO, |s, (f, v)| s + f.times(v))
    );
}

#[test]
fn projected_model_openings() {
    // Exercise all 18 rows on a whole bank of actual INT4 bit planes.
    // The blind is part of the preimage, including the negative coefficients.
    use crate::moe_transformer::{Model, Shape};
    let m = Model::new(Shape::SMALL, Some([6; 32]));
    let key = Key::new("bit columns", m.h + BLIND);
    let mut w = m.weights();
    for v in &mut w {
        hide(v);
    }
    let cm: Vec<_> = w.iter().map(|x| key.commit(x)).collect();
    let mut rng = Coins::new(&[15; 32]);
    for _ in 0..18 {
        let mut u = vec![0; key.n];
        let mut v = vec![0; C];
        for (col, c) in w.iter().zip(&cm) {
            let r = rng.word() as i8 as i64;
            for (x, &y) in u.iter_mut().zip(col) {
                *x += r * y;
            }
            for (x, &y) in v.iter_mut().zip(c) {
                *x = red(*x + mul(signed(r), y));
            }
        }
        assert_eq!(key.commit(&u), v);
    }
}

// Root preimages use one 256-ring block key. Bind the block index as
// well as its contents: independent random ring multipliers on each
// of the seven outputs combine the ordered blocks into one image.
pub const BLOCK: usize = 256 * D;
pub struct RootKey {
    base: Key,
    mix: std::sync::Arc<Vec<u64>>,
}
impl RootKey {
    pub fn new(label: &str, n: usize) -> Self {
        let base = Key::new(&format!("block/{label}"), n.min(BLOCK));
        let mut h = blake3::Hasher::new_derive_key("sparkprove/root-blocks/v3");
        h.update(label.as_bytes());
        h.update(&(n as u64).to_le_bytes());
        Self {
            base,
            mix: matrix(h.finalize().as_bytes(), C * n.div_ceil(BLOCK)).into(),
        }
    }
    pub fn verifier(label: &str, n: usize) -> Self {
        let base = Key::verifier(&format!("block/{label}"), n.min(BLOCK));
        let mut h = blake3::Hasher::new_derive_key("sparkprove/root-blocks/v3");
        h.update(label.as_bytes());
        h.update(&(n as u64).to_le_bytes());
        Self {
            base,
            #[cfg(not(target_arch = "wasm32"))]
            mix: matrix(h.finalize().as_bytes(), C * n.div_ceil(BLOCK)).into(),
            #[cfg(target_arch = "wasm32")]
            mix: crate::cached_matrix(*h.finalize().as_bytes(), C * n.div_ceil(BLOCK), matrix),
        }
    }
    pub fn commit(&self, x: &[i64], sparse: bool) -> Image {
        x.par_chunks(BLOCK)
            .zip(self.mix.par_chunks(C))
            .map(|(block, mix)| {
                let mut acc = vec![0u128; C];
                let mut count = 0usize;
                for (s, k) in block.chunks_exact(D).zip(self.base.a.chunks_exact(C)) {
                    if sparse && s.iter().all(|&x| x == 0) {
                        continue;
                    }
                    let u = ntt(s);
                    for j in 0..C {
                        acc[j] += u128::from(u[j % D]) * u128::from(k[j]);
                    }
                    count += 1;
                    if count == 32 {
                        for u in &mut acc {
                            *u = u128::from(reduce_u128(*u));
                        }
                        count = 0;
                    }
                }
                acc.into_iter()
                    .zip(mix)
                    .map(|(x, &m)| mul(reduce_u128(x), m))
                    .collect::<Vec<_>>()
            })
            .reduce(
                || vec![0; C],
                |mut a, b| {
                    for (x, y) in a.iter_mut().zip(b) {
                        *x = red(*x + y);
                    }
                    a
                },
            )
    }
    #[cfg(target_arch = "wasm32")]
    pub fn adjoint(&self, w: &[F], dest: &mut [F], _parallel: bool) {
        let mut v = vec![ZERO; C];
        for (i, block) in dest.chunks_mut(BLOCK).enumerate() {
            let mix = crate::simd::row(&self.mix, i);
            for ((dst, &x), &a) in v.iter_mut().zip(w).zip(&mix) {
                *dst = x.scale(a);
            }
            crate::simd::adjoint(&self.base.a, &v, block);
        }
    }
    #[cfg(not(target_arch = "wasm32"))]
    pub fn adjoint(&self, w: &[F], dest: &mut [F], parallel: bool) {
        let generated;
        let base_a: &[u64] = if self.base.a.is_empty() {
            generated = matrix(&self.base.seed, self.base.n * RANK);
            &generated
        } else {
            &self.base.a
        };
        let run = |(block, mix): (&mut [F], &[u64])| {
            let v: Vec<_> = w.iter().zip(mix).map(|(&x, &a)| x.scale(a)).collect();
            for (dst, m) in block.chunks_mut(D).zip(base_a.chunks_exact(C)) {
                for j in 0..C {
                    dst[j % D] += v[j].scale(m[j]);
                }
                transpose(dst);
            }
        };
        if parallel {
            dest.par_chunks_mut(BLOCK)
                .zip(self.mix.par_chunks(C))
                .for_each(run);
        } else {
            dest.chunks_mut(BLOCK).zip(self.mix.chunks(C)).for_each(run);
        }
    }
}

// Apply the forward butterfly to a cubic-extension row. The verifier
// evaluates <A^T w, eq> as <w, A eq> without constructing A^T w.
pub fn forward(a: &mut [F]) {
    assert_eq!(a.len(), D);
    let z = twiddles();
    for k in 0..8 {
        let d = 128 >> k;
        for (j, pair) in a.chunks_exact_mut(2 * d).enumerate() {
            let w = z[(1 << k) + j];
            for t in 0..d {
                let v = pair[t + d].scale(w);
                let u = pair[t];
                pair[t] = u + v;
                pair[t + d] = u - v;
            }
        }
    }
}
impl RootKey {
    pub fn at(&self, w: &[F], r: &[F], offset: usize, len: usize) -> F {
        const B: usize = BLOCK / D;
        let mut low = eq(&r[..8]);
        forward(&mut low);
        let middle = eq(&r[8..16]);
        let upper = eq(&r[16..]);
        // The start offset may split a logical block across two
        // consecutive equality weights. The final block can be short.
        let start = offset / D;
        let split = B - start % B;
        let short = len / D % B;
        let block_rings = (len / D).min(B);
        let mut side_weights = [[ZERO; C]; 2];
        let mut side_tail = [[ZERO; C]; 2];
        for side in 0..2 {
            let range = if side == 0 { 0..split } else { split..B };
            if range.is_empty() {
                continue;
            }
            let complete = len / BLOCK + usize::from(short >= range.end);
            let first = start / B + side;
            if complete > 0 {
                let scales = &upper[first..][..complete];
                #[cfg(not(target_arch = "wasm32"))]
                let matrix = &self.mix[..complete * C];
                #[cfg(target_arch = "wasm32")]
                side_weights[side].copy_from_slice(&crate::simd::contract(&self.mix, 0, scales));
                #[cfg(not(target_arch = "wasm32"))]
                for (mix, &scale) in matrix.chunks_exact(C).zip(scales) {
                    for (x, &v) in side_weights[side].iter_mut().zip(mix) {
                        *x += scale.scale(v);
                    }
                }
            }
            if range.start < short && short < range.end {
                let scale = upper[first + complete];
                #[cfg(target_arch = "wasm32")]
                let tail = crate::simd::row(&self.mix, complete);
                #[cfg(not(target_arch = "wasm32"))]
                let tail = &self.mix[complete * C..];
                for (x, &v) in side_tail[side].iter_mut().zip(tail.iter()) {
                    *x = scale.scale(v);
                }
            }
        }
        #[cfg(target_arch = "wasm32")]
        let [u0, v0, u1, v1] = {
            let mut mid = middle;
            mid.rotate_left(start % B);
            std::array::from_fn(|bucket| {
                let l = (if bucket & 2 == 0 { 0 } else { split }).max(if bucket & 1 == 0 {
                    0
                } else {
                    short
                });
                let h = (if bucket & 2 == 0 { split } else { B })
                    .min(if bucket & 1 == 0 { short } else { B })
                    .min(block_rings);
                let l = l.min(h);
                crate::simd::contract(&self.base.a, l, &mid[l..h])
            })
        };
        #[cfg(not(target_arch = "wasm32"))]
        let [u0, v0, u1, v1] = self.stream_blocks(block_rings, &middle, start, split, short);
        let mut result = ZERO;
        for j in 0..C {
            let wl = w[j] * low[j % D];
            let s0 = side_weights[0][j] * (u0[j] + v0[j]) + side_tail[0][j] * u0[j];
            let s1 = side_weights[1][j] * (u1[j] + v1[j]) + side_tail[1][j] * u1[j];
            result += wl * (s0 + s1);
        }
        result
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn stream_blocks(
        &self,
        block_rings: usize,
        middle: &[F],
        start: usize,
        split: usize,
        short: usize,
    ) -> [Vec<F>; 4] {
        const B: usize = BLOCK / D;
        let total_words = block_rings * C;
        let stripes = total_words.div_ceil(8192);
        let workers = rayon::current_num_threads().max(1).min(stripes);
        let per_worker = stripes.div_ceil(workers);
        let seed = self.base.seed;
        (0..workers)
            .into_par_iter()
            .map(|tid| {
                let s0 = tid * per_worker;
                let s1 = (s0 + per_worker).min(stripes);
                let mut out: [Vec<F>; 4] = std::array::from_fn(|_| vec![ZERO; C]);
                if s0 >= s1 {
                    return out;
                }
                let mut acc = vec![[[0u128; 3]; 4]; C];
                let mut pending = 0usize;
                let flush = |acc: &mut [[[u128; 3]; 4]], out: &mut [Vec<F>; 4]| {
                    for j in 0..C {
                        for b in 0..4 {
                            let a = acc[j][b];
                            if (a[0] | a[1] | a[2]) != 0 {
                                out[b][j] += F(a.map(reduce_u128));
                                acc[j][b] = [0; 3];
                            }
                        }
                    }
                };
                for s_idx in s0..s1 {
                    let st = s_idx * 8192;
                    let en = (st + 8192).min(total_words);
                    let child = blake3::keyed_hash(&seed, &(s_idx as u64).to_le_bytes());
                    let mut rng = Coins::new(child.as_bytes());
                    let mut pos = st;
                    while pos < en {
                        let i = pos / C;
                        let j_st = pos % C;
                        let l = (C - j_st).min(en - pos);
                        let bucket = (usize::from(i >= split) << 1) | usize::from(i >= short);
                        let [m0, m1, m2] = middle[(start + i) % B].0.map(u128::from);
                        if (m0 | m1 | m2) == 0 {
                            for _ in 0..l {
                                let _ = rng.base();
                            }
                        } else {
                            for a in &mut acc[j_st..j_st + l] {
                                let x = rng.base() as u128;
                                a[bucket][0] += m0 * x;
                                a[bucket][1] += m1 * x;
                                a[bucket][2] += m2 * x;
                            }
                        }
                        pos += l;
                    }
                    pending += 1;
                    if pending == 6 {
                        flush(&mut acc, &mut out);
                        pending = 0;
                    }
                }
                if pending > 0 {
                    flush(&mut acc, &mut out);
                }
                out
            })
            .reduce(
                || std::array::from_fn(|_| vec![ZERO; C]),
                |mut a, b| {
                    for k in 0..4 {
                        for (x, y) in a[k].iter_mut().zip(&b[k]) {
                            *x += *y;
                        }
                    }
                    a
                },
            )
    }
}

#[test]
fn unaligned_block_adjoint() {
    let mut rng = Coins::new(&[9; 32]);
    let n = 2 * BLOCK + 7 * D;
    let key = RootKey::new("block test", n);
    let w: Vec<_> = (0..C).map(|_| rng.f()).collect();
    let r: Vec<_> = (0..18).map(|_| rng.f()).collect();
    let point = eq(&r);
    let mut t = vec![ZERO; n];
    key.adjoint(&w, &mut t, false);
    for offset in [0, 4 * D, BLOCK - 3 * D] {
        assert_eq!(
            key.at(&w, &r, offset, n),
            crate::sumcheck::dot(&t, &point[offset..offset + n])
        );
    }
}

// [X^k] a(X^-1) y(X) gives the scalar product of a with the kth
// signed rotation of y. All three evaluation planes share the same y.
pub fn correlations(a: &mut [[F; D]; 3], y: &[F]) {
    let mut fy = y.to_vec();
    forward(&mut fy);
    let inv = pow(D as u64, P - 2);
    let reverse = |v: &mut [F]| {
        v[1..].reverse();
        for x in &mut v[1..] {
            *x = -*x;
        }
    };
    for v in a {
        reverse(v);
        forward(v);
        for (z, &u) in v.iter_mut().zip(&fy) {
            *z = (*z * u).scale(inv);
        }
        transpose(v);
        reverse(v);
    }
}

#[test]
fn rotation_products() {
    let mut rng = Coins::new(&[92; 32]);
    let a = std::array::from_fn(|_| std::array::from_fn(|_| rng.f()));
    let y: [F; D] = std::array::from_fn(|_| rng.f());
    let mut v = a;
    correlations(&mut v, &y);
    for p in 0..3 {
        for k in 0..D {
            let expected = (0..D).fold(ZERO, |s, j| {
                let x = a[p][j] * y[(j + k) % D];
                if j + k < D {
                    s + x
                } else {
                    s - x
                }
            });
            assert_eq!(expected, v[p][k]);
        }
    }
}
